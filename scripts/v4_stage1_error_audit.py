"""Stage 1 (lead_harmony_v4): Deep VAL-only error audit of lead_harmony_v3.pt.
- Verifies v3 checkpoint SHA-256, POP909 698/86/86 split manifest, and exact v3 val metrics.
- Breaks down VAL errors (86 songs, 12,688 explicit maj/min slots; TEST NOT TOUCHED):
  1. Wrong root & most-confused root intervals.
  2. Right root with wrong major/minor or power class.
  3. Chord-change timing: early, late, false-alarm (unnecessary), and missed changes.
  4. Contextual error slices: sparse melody, repeated/static melody notes, tonality shifts.
  5. High-confidence errors (p >= 0.70 and p >= 0.85): counts, intervals, and top failure patterns.
  6. Per-song val accuracy distribution (worst 10 & best 10 songs) to guide Stage 2 experiments.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_plan import STEPS
from songgen.cover.lead_harmony import (
    KS_MAJOR,
    KS_MINOR,
    chord24_to_36,
    estimate_melody_key_distribution,
    load_lead_harmony_checkpoint,
)
from stage1_reproduce_h1_and_errors import chord_change_f1

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V3_DIR = H / "outputs/arrangement_lead_harmony_v3"
V3_CKPT = V3_DIR / "lead_harmony_v3.pt"
EXPECTED_V3_SHA = "cda4314af07bde441c79c34da525f053ce081ef51507c25380d1d5475ffa46a7"
CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"
MANIFEST_CSV = V3_DIR / "pop909_split_manifest.csv"
CACHE_PT = V3_DIR / "pop909_full_song_cache.pt"
OUT = H / "outputs/arrangement_lead_harmony_v4"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v3_sha = sha256_file(V3_CKPT)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert v3_sha == EXPECTED_V3_SHA, f"v3 SHA mismatch: {v3_sha}"
    assert clean_sha == EXPECTED_CLEAN_SHA, f"clean planner SHA mismatch: {clean_sha}"

    with MANIFEST_CSV.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    groups = {sp: {r["composition_group"] for r in manifest if r["split"] == sp} for sp in ("train", "val", "test")}
    split_check = {
        "counts": {sp: sum(1 for r in manifest if r["split"] == sp) for sp in ("train", "val", "test")},
        "unique_groups": {sp: len(groups[sp]) for sp in ("train", "val", "test")},
        "overlaps": {
            "train_val": len(groups["train"] & groups["val"]),
            "train_test": len(groups["train"] & groups["test"]),
            "val_test": len(groups["val"] & groups["test"]),
        },
    }
    assert all(v == 0 for v in split_check["overlaps"].values())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, dec, meta = load_lead_harmony_checkpoint(V3_CKPT)
    model = model.to(device).eval()

    full = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    val_songs = full["val"]  # STRICTLY VAL ONLY — TEST NOT TOUCHED!

    iv_names = {
        1: "+1 (m2)", 2: "+2 (M2)", 3: "+3 (m3/rel-maj)", 4: "+4 (M3)",
        5: "+5 (P4/subdom)", 6: "+6 (TT)", 7: "+7 (P5/dom)", 8: "+8 (m6)",
        9: "+9 (M6/rel-min)", 10: "+10 (m7)", 11: "+11 (M7)",
    }

    # Aggregate counters
    tot_r_val = tot_r_hit = tot_mm_val = tot_mm_hit = 0
    song_r_accs, song_mm_accs = [], []
    per_song = []

    root_iv_err = Counter()
    rr_power = rr_mm = 0
    # Change timing counters
    exact_tp = exact_p = exact_g = 0
    tol1_tp = tol1_p = tol1_g = 0
    chg_false_alarm = chg_missed = chg_early_1 = chg_late_1 = chg_gold_tot = 0
    # Contextual slices (total valid slots & wrong slots in each slice)
    slice_tot = Counter()
    slice_hit = Counter()
    # High-confidence errors
    hc70_tot = hc70_err = hc85_tot = hc85_err = 0
    hc70_iv = Counter()
    hc70_slices = Counter()
    hc70_margin_hist = []
    # Top-2 / Top-3 recall (how often is the gold chord #2 or #3 when v3 misses? Crucial for reranking!)
    top2_hit = top3_hit = 0
    top2_close_margin_05 = top2_close_margin_10 = 0

    with torch.inference_mode():
        for song in val_songs:
            feats = song["feats"]  # [T, 72]
            n_slots = song["n_slots"]
            roots = song["roots"]
            mm = song["majmin"]
            lead = song["lead"]

            x = torch.from_numpy(feats).unsqueeze(0).to(device)
            _, logits24, _ = model(x)
            logp24 = F.log_softmax(logits24[0], dim=-1).cpu().numpy()
            probs24 = np.exp(logp24)
            order24 = np.argsort(-logp24, axis=-1)
            pred24 = order24[:, 0]
            pred36 = chord24_to_36(pred24)
            pred_r = pred36 // 3

            # Melody-only slice annotations
            slot_pc = np.zeros((n_slots, 12), dtype=np.float32)
            slot_unique_pitches = [set() for _ in range(n_slots)]
            for pos, pt, dur in lead:
                s0 = max(0, pos // STEPS)
                s1 = min(n_slots - 1, (pos + max(1, dur) - 1) // STEPS)
                for sl in range(s0, s1 + 1):
                    ov = min(pos + dur, (sl + 1) * STEPS) - max(pos, sl * STEPS)
                    if ov > 0:
                        slot_pc[sl, pt % 12] += ov
                        slot_unique_pitches[sl].add(pt % 12)
            slot_dur = slot_pc.sum(axis=1)

            g_key = int(estimate_melody_key_distribution(feats[0, 48:60]).argmax())
            loc_shift = np.zeros(n_slots, dtype=bool)
            repeated_note = np.zeros(n_slots, dtype=bool)
            for t in range(n_slots):
                lk = int(estimate_melody_key_distribution(feats[t, 36:48]).argmax())
                if lk != g_key:
                    loc_shift[t] = True
                # Repeated/static melody note: single dominant pitch class (>=85% of slot) OR same top PC as prev slot with high cosine
                if slot_dur[t] > 0:
                    dom_frac = float(slot_pc[t].max() / slot_dur[t])
                    prev_same = False
                    if t > 0 and slot_dur[t - 1] > 0:
                        c = float(np.dot(slot_pc[t], slot_pc[t - 1]) / (np.linalg.norm(slot_pc[t]) * np.linalg.norm(slot_pc[t - 1]) + 1e-8))
                        prev_same = c >= 0.85
                    if dom_frac >= 0.85 or prev_same:
                        repeated_note[t] = True

            rm = roots >= 0
            mmm = mm >= 0
            sr = float((pred_r[rm] == roots[rm]).mean()) if rm.any() else None
            sm = float((pred36[mmm] == mm[mmm]).mean()) if mmm.any() else None
            if sr is not None:
                song_r_accs.append(sr)
                tot_r_val += int(rm.sum())
                tot_r_hit += int((pred_r[rm] == roots[rm]).sum())
            if sm is not None:
                song_mm_accs.append(sm)
                tot_mm_val += int(mmm.sum())
                tot_mm_hit += int((pred36[mmm] == mm[mmm]).sum())

            f0 = chord_change_f1(pred36, mm, mmm, tol=0)
            f1 = chord_change_f1(pred36, mm, mmm, tol=1)
            exact_tp += f0["tp"]; exact_p += f0["pred_changes"]; exact_g += f0["gold_changes"]
            tol1_tp += f1["tp"]; tol1_p += f1["pred_changes"]; tol1_g += f1["gold_changes"]

            # Detailed change timing audit (exact match, false alarm, missed, early, late)
            for t in range(1, n_slots):
                if not (mmm[t] and mmm[t - 1]):
                    continue
                g_chg = (mm[t] != mm[t - 1])
                p_chg = (pred36[t] != pred36[t - 1])
                if g_chg:
                    chg_gold_tot += 1
                    if not p_chg:
                        chg_missed += 1
                    if t + 1 < n_slots and pred_r[t] == roots[t - 1] and pred_r[t + 1] == roots[t]:
                        chg_late_1 += 1
                    if pred_r[t - 1] == roots[t] and pred_r[t] == roots[t]:
                        chg_early_1 += 1
                else:
                    if p_chg:
                        chg_false_alarm += 1

            # Per-slot error breakdown
            for t in range(n_slots):
                if not mmm[t]:
                    continue
                gmm36 = int(mm[t])
                gmm24 = (gmm36 // 3) * 2 + (gmm36 % 3)
                p36 = int(pred36[t])
                hit = (p36 == gmm36)
                max_p = float(probs24[t, order24[t, 0]])
                margin = float(logp24[t, order24[t, 0]] - logp24[t, order24[t, 1]])

                if gmm24 in order24[t, :2]:
                    top2_hit += 1
                    if (not hit) and margin <= 0.5:
                        top2_close_margin_05 += 1
                    if (not hit) and margin <= 1.0:
                        top2_close_margin_10 += 1
                if gmm24 in order24[t, :3]:
                    top3_hit += 1

                # Slices
                is_sparse = slot_dur[t] <= 2.0
                is_rep = bool(repeated_note[t]) and not is_sparse
                is_mod = bool(loc_shift[t])
                is_downbeat = (t % 2 == 0)
                is_chg_slot = (t > 0 and mmm[t - 1] and mm[t] != mm[t - 1])
                is_stay_slot = (t > 0 and mmm[t - 1] and mm[t] == mm[t - 1])

                for sname, flag in (
                    ("all_valid_mm", True),
                    ("sparse_melody_le2", is_sparse),
                    ("dense_melody_gt2", not is_sparse),
                    ("repeated_or_static_note", is_rep),
                    ("local_tonality_shift", is_mod),
                    ("in_global_melody_key", not is_mod),
                    ("bar_downbeat_slot", is_downbeat),
                    ("mid_bar_slot", not is_downbeat),
                    ("at_gold_chord_change", is_chg_slot),
                    ("at_gold_chord_stay", is_stay_slot),
                ):
                    if flag:
                        slice_tot[sname] += 1
                        if hit:
                            slice_hit[sname] += 1

                if max_p >= 0.70:
                    hc70_tot += 1
                    if not hit:
                        hc70_err += 1
                        hc70_margin_hist.append(margin)
                        if is_sparse:
                            hc70_slices["sparse_melody"] += 1
                        if is_rep:
                            hc70_slices["repeated_note"] += 1
                        if is_mod:
                            hc70_slices["tonality_shift"] += 1
                        if is_chg_slot:
                            hc70_slices["at_chord_change"] += 1
                        pr_t, gr_t = p36 // 3, gmm36 // 3
                        if pr_t == gr_t:
                            hc70_iv["right_root_wrong_mm"] += 1
                        else:
                            hc70_iv[iv_names[(pr_t - gr_t) % 12]] += 1
                if max_p >= 0.85:
                    hc85_tot += 1
                    if not hit:
                        hc85_err += 1

                if not hit:
                    pr_t, gr_t = p36 // 3, gmm36 // 3
                    if pr_t == gr_t:
                        if (p36 % 3) == 2:
                            rr_power += 1
                        else:
                            rr_mm += 1
                    else:
                        root_iv_err[(pr_t - gr_t) % 12] += 1

            per_song.append({
                "piece_id": song["piece_id"], "artist": song["artist"], "name": song["name"],
                "bars": song["bars"], "valid_mm": int(mmm.sum()),
                "root_acc": round(sr, 4) if sr is not None else None,
                "mm_acc": round(sm, 4) if sm is not None else None,
                "exact_chg_f1": round(f0["f1"], 4),
            })

    per_song_sorted = sorted(per_song, key=lambda r: r["mm_acc"] or 0.0)
    slice_report = {
        k: {
            "valid_slots": int(slice_tot[k]),
            "correct": int(slice_hit[k]),
            "errors": int(slice_tot[k] - slice_hit[k]),
            "accuracy": round(slice_hit[k] / max(1, slice_tot[k]), 4),
        }
        for k in (
            "all_valid_mm", "sparse_melody_le2", "dense_melody_gt2", "repeated_or_static_note",
            "local_tonality_shift", "in_global_melody_key", "bar_downbeat_slot", "mid_bar_slot",
            "at_gold_chord_change", "at_gold_chord_stay",
        )
    }

    report = {
        "v3_checkpoint": str(V3_CKPT),
        "v3_sha256": v3_sha,
        "clean_planner_sha256": clean_sha,
        "split_integrity": split_check,
        "val_summary_repro": {
            "n_songs": len(val_songs),
            "valid_root_slots": tot_r_val,
            "valid_majmin_slots": tot_mm_val,
            "root_acc_macro": round(float(np.mean(song_r_accs)), 4),
            "root_acc_micro": round(tot_r_hit / max(1, tot_r_val), 4),
            "majmin_acc_macro": round(float(np.mean(song_mm_accs)), 4),
            "majmin_acc_micro": round(tot_mm_hit / max(1, tot_mm_val), 4),
            "majmin_correct_over_valid": f"{tot_mm_hit}/{tot_mm_val}",
            "top2_recall_micro": round(top2_hit / max(1, tot_mm_val), 4),
            "top3_recall_micro": round(top3_hit / max(1, tot_mm_val), 4),
            "missed_slots_where_gold_is_top2_margin_le_0_5": top2_close_margin_05,
            "missed_slots_where_gold_is_top2_margin_le_1_0": top2_close_margin_10,
            "exact_chord_change_f1": round(2 * exact_tp / max(1, exact_p + exact_g), 4),
            "tol1_chord_change_f1": round(2 * tol1_tp / max(1, tol1_p + tol1_g), 4),
            "song_mm_percentiles": {
                "p10": round(float(np.percentile(song_mm_accs, 10)), 4),
                "p25": round(float(np.percentile(song_mm_accs, 25)), 4),
                "median": round(float(np.median(song_mm_accs)), 4),
                "p75": round(float(np.percentile(song_mm_accs, 75)), 4),
                "p90": round(float(np.percentile(song_mm_accs, 90)), 4),
                "std": round(float(np.std(song_mm_accs)), 4),
            },
        },
        "right_root_confusion": {
            "right_root_wrong_major_minor": rr_mm,
            "right_root_predicted_power": rr_power,
        },
        "wrong_root_total": sum(root_iv_err.values()),
        "wrong_root_by_interval": {iv_names[k]: int(root_iv_err[k]) for k in range(1, 12)},
        "chord_change_timing_errors": {
            "gold_changes": chg_gold_tot,
            "pred_changes": exact_p,
            "exact_tp": exact_tp,
            "missed_changes": chg_missed,
            "false_alarm_changes": chg_false_alarm,
            "early_by_1_slot": chg_early_1,
            "late_by_1_slot": chg_late_1,
        },
        "contextual_error_slices": slice_report,
        "high_confidence_errors": {
            "p_ge_0_70_total": hc70_tot,
            "p_ge_0_70_errors": hc70_err,
            "p_ge_0_70_error_rate": round(hc70_err / max(1, hc70_tot), 4),
            "p_ge_0_85_total": hc85_tot,
            "p_ge_0_85_errors": hc85_err,
            "p_ge_0_85_error_rate": round(hc85_err / max(1, hc85_tot), 4),
            "p_ge_0_70_by_interval": dict(hc70_iv.most_common()),
            "p_ge_0_70_by_context": dict(hc70_slices),
        },
        "worst_10_val_songs": per_song_sorted[:10],
        "best_10_val_songs": per_song_sorted[-10:],
    }
    (OUT / "stage1_v3_val_error_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Also copy split manifest to outputs/arrangement_lead_harmony_v4/
    (OUT / "pop909_split_manifest.csv").write_text(MANIFEST_CSV.read_text(encoding="utf-8"), encoding="utf-8")

    print("=== STAGE 1: V3 VAL ERROR AUDIT (86 SONGS, TEST NOT TOUCHED) ===")
    print(json.dumps({k: v for k, v in report.items() if k not in ("worst_10_val_songs", "best_10_val_songs")}, indent=2))
    print("\nWorst 5 VAL songs:", json.dumps(per_song_sorted[:5], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
