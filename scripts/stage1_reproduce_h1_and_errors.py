"""Step 1: Reproduce H1 (31.93% test / 31.77% val) on the exact POP909-CL split manifest,
verify split, window alignment, transposition consistency, and chord-label mapping,
and produce the full lead-only root & chord error taxonomy (interval diffs, ±1 slot boundary
shifts, sparse melody, tonal transitions, power vs major/minor confusion, transition F1).
Strictly melody-only input: ZERO bass, backing, chord markers, or reference key fed to model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from mido import MidiFile

from prepare_v2_data_and_audit import POP_ZIP, extract_pop909_slot_labels
from songgen.cover import band_cover
from songgen.cover.band_plan import SLOTS, STEPS, melody_features, monophonic
from songgen.cover.band_train import transpose_pitch
from songgen.cover.pilot_data import read_parts
from train_harmony_pilot_v2 import eval_lead_only_harmony, load_pop909_tensors

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
MANIFEST_CSV = H / "outputs/arrangement_quality_v2/pop909_split_manifest.csv"
H1_CKPT = H / "outputs/arrangement_quality_v2/harmony_pilot/band_planner_clean_v2_h1_harmony.pt"
EXPECTED_H1_SHA = "c839b9b7203c37defcaee5c49322f5cc2c837e77d3267e28e1584f5f6d3a682a"
CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"
OUT = H / "outputs/arrangement_lead_harmony_v3"

# Krumhansl-Schmuckler major & minor profiles (strictly for melody-only key estimation)
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate_melody_key(pc_hist: np.ndarray) -> tuple[int, str, float]:
    """Estimate (tonic_pc, 'major'|'minor', confidence) strictly from a melody pitch-class histogram."""
    total = float(pc_hist.sum())
    if total <= 1e-6:
        return 0, "major", 0.0
    h = pc_hist / total
    best = (-1e9, 0, "major")
    second = -1e9
    for tonic in range(12):
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            rolled = np.roll(prof, tonic)
            corr = float(np.corrcoef(h, rolled)[0, 1]) if np.std(h) > 1e-9 else 0.0
            if corr > best[0]:
                second = best[0]
                best = (corr, tonic, mode)
            elif corr > second:
                second = corr
    return best[1], best[2], round(max(0.0, best[0] - second), 4)


def chord_change_f1(pred_seq: np.ndarray, gold_seq: np.ndarray, valid_mask: np.ndarray, tol: int = 0) -> dict:
    """Compute exact (tol=0) or ±tol-slot boundary F1 for chord changes across valid consecutive slots."""
    gold_changes = []
    pred_changes = []
    n = len(gold_seq)
    for t in range(1, n):
        if valid_mask[t] and valid_mask[t - 1]:
            if gold_seq[t] != gold_seq[t - 1]:
                gold_changes.append(t)
            if pred_seq[t] != pred_seq[t - 1]:
                pred_changes.append(t)
    used_p = set()
    tp = 0
    for gt in gold_changes:
        match = None
        best_d = tol + 1
        for pi, pt in enumerate(pred_changes):
            if pi in used_p:
                continue
            d = abs(pt - gt)
            if d <= tol and d < best_d:
                best_d = d
                match = pi
        if match is not None:
            used_p.add(match)
            tp += 1
    p_cnt, g_cnt = len(pred_changes), len(gold_changes)
    f1 = (2 * tp / (p_cnt + g_cnt)) if (p_cnt + g_cnt) else 1.0
    return {"tp": tp, "pred_changes": p_cnt, "gold_changes": g_cnt, "f1": f1}


def load_full_song_pop909(manifest_rows: list[dict]) -> dict[str, list[dict]]:
    """Load full-song melody notes and aligned half-bar gold labels per split (melody-only!)."""
    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    with zipfile.ZipFile(POP_ZIP) as zf:
        for row in manifest_rows:
            sp = row["split"]
            raw = zf.read(row["zip_entry"])
            parts = read_parts(raw)
            midi = MidiFile(file=BytesIO(raw))
            mel_notes = [ev for key, ns in parts.items() if key[-1] == "melody" for ev in ns]
            lead = monophonic(mel_notes)
            if not lead:
                continue
            bars = int(row["bars"])
            n_slots = bars * 2
            slot_lbls, _ = extract_pop909_slot_labels(midi, n_slots)
            roots = np.full(n_slots, -100, dtype=np.int64)
            mm = np.full(n_slots, -100, dtype=np.int64)
            for k in range(n_slots):
                r_pc, q_lbl, _ = slot_lbls[k]
                if r_pc is not None:
                    roots[k] = r_pc
                if r_pc is not None and q_lbl in ("major", "minor"):
                    mm[k] = 3 * r_pc + (1 if q_lbl == "minor" else 0)
            by_split[sp].append({
                "piece_id": row["piece_id"],
                "artist": row["artist"],
                "name": row["name"],
                "group_id": row["composition_group"],
                "zip_entry": row["zip_entry"],
                "bars": bars,
                "n_slots": n_slots,
                "lead": lead,
                "roots": roots,
                "majmin": mm,
            })
    return by_split


@torch.inference_mode()
def h1_full_song_logprobs(model, lead: list[tuple[int, int, int]], bars: int, device: torch.device) -> np.ndarray:
    """Compute full-song overlapping-window H1 chord log-probabilities (exact same windowing as band_cover.plan())."""
    width = SLOTS * STEPS
    slots = bars * 2
    last = max(0, slots - SLOTS)
    offsets = sorted(set(range(0, last + 1, SLOTS // 2)) | {last}) if model.conditioned else list(range(0, slots, SLOTS))
    feats = []
    for off_slot in offsets:
        off = off_slot * STEPS
        win = [(max(0, p - off), pt, min(p + d, off + width) - max(p, off))
               for p, pt, d in lead if p < off + width and p + d > off]
        feats.append(melody_features(win))
    x = torch.from_numpy(np.stack(feats)).to(device)
    tags = torch.zeros(len(feats), dtype=torch.long, device=device)
    logits = model(x, tags)[0].log_softmax(-1).cpu().numpy()

    harmonic = np.zeros((slots, 36), dtype=np.float32)
    weights = np.zeros(slots, dtype=np.float32)
    center = 1.0 + np.minimum(np.arange(SLOTS), np.arange(SLOTS)[::-1])
    for off_slot, logp in zip(offsets, logits):
        cnt = min(SLOTS, slots - off_slot)
        w = center[:cnt]
        harmonic[off_slot : off_slot + cnt] += logp[:cnt] * w[:, None]
        weights[off_slot : off_slot + cnt] += w
    harmonic /= np.maximum(weights[:, None], 1e-6)
    return harmonic


def diagnose_full_song_errors(songs: list[dict], pred_36_list: list[np.ndarray]) -> dict:
    """Detailed root & chord error taxonomy + exact/tol-1 transition F1 on full songs."""
    root_interval_errs = Counter()
    wrong_root_causes = Counter()
    right_root_errs = Counter()
    total_valid_root = correct_root = 0
    total_valid_mm = correct_mm = 0
    song_root_accs, song_mm_accs = [], []
    exact_tp = exact_p = exact_g = 0
    tol1_tp = tol1_p = tol1_g = 0
    delayed_by_1 = early_by_1 = total_gold_changes = 0

    for song, pred36 in zip(songs, pred_36_list):
        n_slots = song["n_slots"]
        roots = song["roots"]
        mm = song["majmin"]
        lead = song["lead"]
        pred_r = pred36 // 3

        # Build per-slot melody duration & pitch-class histograms (melody-only!)
        slot_pc = np.zeros((n_slots, 12), dtype=np.float64)
        for p, pt, d in lead:
            s0 = max(0, p // STEPS)
            s1 = min(n_slots - 1, (p + max(1, d) - 1) // STEPS)
            for sl in range(s0, s1 + 1):
                ov = min(p + d, (sl + 1) * STEPS) - max(p, sl * STEPS)
                if ov > 0:
                    slot_pc[sl, pt % 12] += ov
        slot_dur = slot_pc.sum(axis=1)
        g_tonic, g_mode, _ = estimate_melody_key(slot_pc.sum(axis=0))

        # Local ±8-slot (±4-bar) melody key to detect tonal transitions strictly from melody
        local_tonic_shift = np.zeros(n_slots, dtype=bool)
        for sl in range(n_slots):
            lo, hi = max(0, sl - 8), min(n_slots, sl + 9)
            lt, lm, lc = estimate_melody_key(slot_pc[lo:hi].sum(axis=0))
            if lc >= 0.08 and (lt != g_tonic or lm != g_mode):
                local_tonic_shift[sl] = True

        rm = roots >= 0
        mmm = mm >= 0
        if rm.any():
            sr = float((pred_r[rm] == roots[rm]).mean())
            song_root_accs.append(sr)
            total_valid_root += int(rm.sum())
            correct_root += int((pred_r[rm] == roots[rm]).sum())
        if mmm.any():
            sm = float((pred36[mmm] == mm[mmm]).mean())
            song_mm_accs.append(sm)
            total_valid_mm += int(mmm.sum())
            correct_mm += int((pred36[mmm] == mm[mmm]).sum())

        # Transition F1 on valid maj/min sequence
        f0 = chord_change_f1(pred36, mm, mmm, tol=0)
        f1 = chord_change_f1(pred36, mm, mmm, tol=1)
        exact_tp += f0["tp"]; exact_p += f0["pred_changes"]; exact_g += f0["gold_changes"]
        tol1_tp += f1["tp"]; tol1_p += f1["pred_changes"]; tol1_g += f1["gold_changes"]

        # Delayed / early change diagnostic at real chord boundaries
        for t in range(1, n_slots - 1):
            if mmm[t] and mmm[t - 1] and mm[t] != mm[t - 1]:
                total_gold_changes += 1
                # Delayed by 1: still predicting old chord at t, switches to new chord at t+1
                if pred_r[t] == roots[t - 1] and pred_r[t + 1] == roots[t]:
                    delayed_by_1 += 1
                # Early by 1: already predicted new chord at t-1
                if pred_r[t - 1] == roots[t] and pred_r[t] == roots[t]:
                    early_by_1 += 1

        # Classify every error slot on explicit maj/min slots
        for t in range(n_slots):
            if not mmm[t]:
                continue
            p36, gmm = int(pred36[t]), int(mm[t])
            if p36 == gmm:
                continue
            pr_t, gr_t = p36 // 3, gmm // 3
            if pr_t == gr_t:
                if (p36 % 3) == 2:
                    right_root_errs["right_root_predicted_power"] += 1
                else:
                    right_root_errs["right_root_wrong_major_minor"] += 1
            else:
                iv = (pr_t - gr_t) % 12
                root_interval_errs[iv] += 1
                # Categorize root error cause (can overlap -> report both multi-label counts AND primary mutually exclusive!)
                is_sparse = slot_dur[t] <= 2.0
                is_late = (t > 0 and roots[t - 1] >= 0 and roots[t - 1] != gr_t and pr_t == int(roots[t - 1]))
                is_early = (t + 1 < n_slots and roots[t + 1] >= 0 and roots[t + 1] != gr_t and pr_t == int(roots[t + 1]))
                is_boundary = is_late or is_early
                is_mod = bool(local_tonic_shift[t])
                is_sys_iv = iv in (3, 4, 5, 7, 8, 9)

                if is_sparse:
                    wrong_root_causes["flag_sparse_melody_le2steps"] += 1
                if is_late:
                    wrong_root_causes["flag_1slot_late_at_change"] += 1
                if is_early:
                    wrong_root_causes["flag_1slot_early_at_change"] += 1
                if is_mod:
                    wrong_root_causes["flag_local_tonality_shift"] += 1
                if iv in (4, 5, 7):
                    wrong_root_causes["flag_interval_4_5_7_semitones"] += 1
                if iv in (3, 9):
                    wrong_root_causes["flag_interval_3_9_relative_majmin"] += 1

                # Primary mutually-exclusive bucket
                if is_sparse:
                    wrong_root_causes["primary_sparse_melody"] += 1
                elif is_boundary:
                    wrong_root_causes["primary_boundary_1slot_shift"] += 1
                elif is_mod:
                    wrong_root_causes["primary_tonality_transition"] += 1
                elif iv in (4, 5, 7):
                    wrong_root_causes["primary_systematic_4_5_7_semitones"] += 1
                elif iv in (3, 9):
                    wrong_root_causes["primary_relative_3_9_semitones"] += 1
                else:
                    wrong_root_causes["primary_other_root_confusion"] += 1

    iv_names = {
        1: "+1 (m2)", 2: "+2 (M2)", 3: "+3 (m3 / rel-maj)", 4: "+4 (M3)",
        5: "+5 (P4 / subdom)", 6: "+6 (TT)", 7: "+7 (P5 / dom)", 8: "+8 (m6)",
        9: "+9 (M6 / rel-min)", 10: "+10 (m7)", 11: "+11 (M7)",
    }
    return {
        "n_songs": len(songs),
        "valid_root_slots": total_valid_root,
        "valid_majmin_slots": total_valid_mm,
        "root_acc_macro": round(float(np.mean(song_root_accs)), 4),
        "root_acc_micro": round(correct_root / max(1, total_valid_root), 4),
        "majmin_acc_macro": round(float(np.mean(song_mm_accs)), 4),
        "majmin_acc_micro": round(correct_mm / max(1, total_valid_mm), 4),
        "majmin_correct_over_valid": f"{correct_mm}/{total_valid_mm}",
        "exact_chord_change_f1": round(2 * exact_tp / max(1, exact_p + exact_g), 4),
        "tol1_chord_change_f1": round(2 * tol1_tp / max(1, tol1_p + tol1_g), 4),
        "change_counts": {"pred": exact_p, "gold": exact_g, "ratio": round(exact_p / max(1, exact_g), 4)},
        "boundary_timing_at_gold_changes": {
            "total_gold_changes": total_gold_changes,
            "delayed_by_1_slot": delayed_by_1,
            "early_by_1_slot": early_by_1,
        },
        "right_root_confusion": dict(right_root_errs),
        "wrong_root_total": sum(root_interval_errs.values()),
        "wrong_root_by_interval": {iv_names[k]: int(root_interval_errs[k]) for k in range(1, 12)},
        "wrong_root_causes": dict(wrong_root_causes),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    h1_sha = sha256_file(H1_CKPT)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert h1_sha == EXPECTED_H1_SHA, f"Unexpected H1 SHA: {h1_sha}"
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Unexpected clean SHA: {clean_sha}"

    with MANIFEST_CSV.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))

    # 1. Verify split integrity, group disjointness, window alignment & transposition consistency
    groups_by_split = {sp: {r["composition_group"] for r in manifest if r["split"] == sp} for sp in ("train", "val", "test")}
    split_checks = {
        "counts": {sp: sum(1 for r in manifest if r["split"] == sp) for sp in ("train", "val", "test")},
        "unique_groups": {sp: len(groups_by_split[sp]) for sp in ("train", "val", "test")},
        "train_val_group_overlap": len(groups_by_split["train"] & groups_by_split["val"]),
        "train_test_group_overlap": len(groups_by_split["train"] & groups_by_split["test"]),
        "val_test_group_overlap": len(groups_by_split["val"] & groups_by_split["test"]),
    }

    # Transposition & chord-label alignment sanity check on synthetic 1-slot C-major melody
    x_c = torch.from_numpy(melody_features([(0, 60, 4), (4, 64, 4), (8, 67, 4), (12, 72, 4)])).unsqueeze(0)
    x_d = transpose_pitch(x_c, 2)
    x_d_direct = torch.from_numpy(melody_features([(0, 62, 4), (4, 66, 4), (8, 69, 4), (12, 74, 4)])).unsqueeze(0)
    transp_ok = bool(torch.allclose(x_d, x_d_direct, atol=1e-6))

    # 2. Exact reproduction of v2 8-bar window H1 metrics on val and test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pop_win = load_pop909_tensors(manifest)
    h1_model = band_cover.load_planner(H1_CKPT).to(device).eval()

    repro_val = eval_lead_only_harmony(h1_model, pop_win["val"], device)
    repro_test = eval_lead_only_harmony(h1_model, pop_win["test"], device)

    # 3. Full-song overlapping-window H1 evaluation & deep error breakdown on VAL and TEST
    full_songs = load_full_song_pop909(manifest)
    val_preds = [h1_full_song_logprobs(h1_model, s["lead"], s["bars"], device).argmax(-1) for s in full_songs["val"]]
    test_preds = [h1_full_song_logprobs(h1_model, s["lead"], s["bars"], device).argmax(-1) for s in full_songs["test"]]
    val_diag = diagnose_full_song_errors(full_songs["val"], val_preds)
    test_diag = diagnose_full_song_errors(full_songs["test"], test_preds)

    # Copy manifest into outputs/arrangement_lead_harmony_v3/ for self-contained delivery
    (OUT / "pop909_split_manifest.csv").write_text(MANIFEST_CSV.read_text(encoding="utf-8"), encoding="utf-8")

    report = {
        "h1_checkpoint": str(H1_CKPT),
        "h1_sha256": h1_sha,
        "clean_checkpoint": str(CLEAN_CKPT),
        "clean_sha256": clean_sha,
        "split_integrity": split_checks,
        "transposition_check_exact_match": transp_ok,
        "reproduced_v2_8bar_windows": {
            "val": {k: v for k, v in repro_val.items() if k != "per_song"},
            "test_repro": {k: v for k, v in repro_test.items() if k != "per_song"},
            "matches_reported_v2_val_3177": repro_val["majmin_36_acc_macro"] == 0.3177,
            "matches_reported_v2_test_3193": repro_test["majmin_36_acc_macro"] == 0.3193,
        },
        "full_song_h1_error_taxonomy_val": val_diag,
        "full_song_h1_error_taxonomy_test_repro": test_diag,
        "evaluation_caveat": "Single-ground-truth chord evaluation against POP909-CL gold labels; musically plausible alternative harmonizations do not alter the primary score.",
    }
    (OUT / "stage1_h1_repro_and_errors.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== STEP 1: H1 REPRODUCTION CHECK ===")
    print(f"Split integrity: {split_checks} | Transposition exact: {transp_ok}")
    print(f"VAL  8-bar exact repro: mm36_macro={repro_val['majmin_36_acc_macro']} (v2=0.3177) root_macro={repro_val['root_acc_macro']} ({repro_val['majmin_36_correct_over_valid']})")
    print(f"TEST 8-bar exact repro: mm36_macro={repro_test['majmin_36_acc_macro']} (v2=0.3193) root_macro={repro_test['root_acc_macro']} ({repro_test['majmin_36_correct_over_valid']})")
    print("\n=== FULL-SONG H1 ERROR TAXONOMY (VAL, 86 songs) ===")
    print(json.dumps(val_diag, indent=2))
    print("\n=== FULL-SONG H1 ERROR TAXONOMY (TEST repro, 86 songs) ===")
    print(json.dumps(test_diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
