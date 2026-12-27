"""Step 3: Evaluate Lead-Only Harmony Prediction AND Cover Output Harmony Preservation separately
on strictly melody-only MIDI inputs (all backing tracks & markers stripped!).
- Compares H1, Candidate A, Candidate B, and Locked Winner on VAL (86 songs).
- Evaluates Locked Winner ONCE on separated TEST (86 songs), explicitly labeled as 'yeniden kıyas'
  (re-comparison, because H1 was previously reported on this test split).
- Verifies exact 0.0 groove drift on band_planner_clean_v2.pt.
Zero audio rendering, zero default changes.
"""

from __future__ import annotations

import csv
import json
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from prepare_v2_data_and_audit import POP_ZIP, extract_pop909_slot_labels
from score_screened_midi import quality
from songgen.cover import band_cover
from songgen.cover.band_plan import STEPS, monophonic
from songgen.cover.character import source_harmony
from songgen.cover.lead_harmony import (
    ChordSequenceDecoder,
    chord24_to_36,
    chord36_to_24,
    load_lead_harmony_checkpoint,
    predict_lead_only_harmony_36,
)
from songgen.cover.pilot_data import read_parts
from stage1_reproduce_h1_and_errors import (
    CLEAN_CKPT,
    EXPECTED_CLEAN_SHA,
    H1_CKPT,
    MANIFEST_CSV,
    OUT,
    chord_change_f1,
    diagnose_full_song_errors,
    h1_full_song_logprobs,
    sha256_file,
)
from stage2_candidates_a_and_b import CACHE_PT, eval_preds_summary, predict_model_logp24


def build_melody_only_midi(src_mid: MidiFile, lead_notes: list[tuple[int, int, int]], tempo: int, bars: int) -> MidiFile:
    """Create a strictly 1-track melody-only MIDI (ZERO backing, ZERO bass, ZERO chord markers!)."""
    tpb = 480
    step_ticks = tpb // 4
    out = MidiFile(ticks_per_beat=tpb)
    t0 = MidiTrack()
    t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(tempo), time=0))
    out.tracks.append(t0)

    tm = MidiTrack()
    tm.name = "melody"
    tm.append(Message("program_change", channel=0, program=0, time=0))
    max_tick = bars * 16 * step_ticks
    evs = []
    for pos, pitch, dur in lead_notes:
        s0 = max(0, int(pos) * step_ticks)
        s1 = min(max_tick, int(pos + max(1, dur)) * step_ticks)
        if s0 < s1:
            evs.append((s0, 1, Message("note_on", channel=0, note=int(pitch), velocity=92)))
            evs.append((s1, 0, Message("note_off", channel=0, note=int(pitch), velocity=0)))
    prev = 0
    for tk, _, m in sorted(evs, key=lambda item: (item[0], item[1])):
        tm.append(m.copy(time=max(0, tk - prev)))
        prev = tk
    tm.append(MetaMessage("end_of_track", time=max(0, max_tick - prev)))
    out.tracks.append(tm)
    return out


def eval_melody_only_cover_output(
    songs: list[dict],
    pred_36_by_method: dict[str, list[np.ndarray]],
    base_planner,
    h1_planner,
    locked_ckpt_path: Path,
    tmp_dir: Path,
    *,
    max_bars: int = 16,
) -> dict:
    """Generate actual Mode E + color_layer_v1 covers from strictly melody-only MIDIs and measure preservation."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    methods = list(pred_36_by_method.keys())
    agg = {
        m: {
            "n_songs": 0, "total_slots": 0, "valid_root": 0, "correct_root": 0,
            "valid_mm": 0, "correct_mm": 0, "song_root": [], "song_mm": [],
            "pred_correct_mm_total": 0, "pred_correct_preserved_in_cover": 0,
            "cover_matches_pred_mm": 0, "pred_valid_mm": 0,
            "exact_tp": 0, "exact_p": 0, "exact_g": 0,
            "tol1_tp": 0, "tol1_p": 0, "tol1_g": 0,
            "lead_exact": 0, "per_song": [],
        }
        for m in methods
    }

    with zipfile.ZipFile(POP_ZIP) as zf:
        for idx, song in enumerate(songs):
            pid = song["piece_id"]
            raw = zf.read(song["zip_entry"])
            src_mid = MidiFile(file=BytesIO(raw))
            total_bars = min(max_bars, int(song["bars"]))
            if total_bars < 8:
                continue
            win_lead = [(p, pt, min(d, total_bars * 16 - p)) for p, pt, d in song["lead"] if p < total_bars * 16]
            if len(win_lead) < 8:
                continue
            tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

            # Build strictly melody-only MIDI (ZERO backing, bass, or markers!)
            mel_mid = build_melody_only_midi(src_mid, win_lead, tempo, total_bars)
            mel_path = tmp_dir / f"{pid}_melody_only.mid"
            mel_mid.save(mel_path)
            mel_parts = read_parts(mel_path.read_bytes())
            lead_key = band_cover.select_lead_key(mel_parts, None)
            mel_lead = monophonic(mel_parts[lead_key])
            n_slots = total_bars * 2
            gold_roots = song["roots"][:n_slots]
            gold_mm = song["majmin"][:n_slots]

            for mname in methods:
                pred_seq = pred_36_by_method[mname][idx][:n_slots]
                out_mid = tmp_dir / f"{pid}_{mname}.mid"
                if mname == "H1_plan_default":
                    band_cover.write_source_aware_cover(
                        out_mid, h1_planner, mel_mid, mel_parts, lead_key, mel_lead, total_bars, tempo, "metal",
                        mode="E", start_bar=1, use_markers=False, full_song=False,
                        add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                        harmony_color_mode="color_layer_v1", ignore_source_chords=True,
                    )
                elif mname == "Locked_v3_cli_path":
                    band_cover.write_source_aware_cover(
                        out_mid, base_planner, mel_mid, mel_parts, lead_key, mel_lead, total_bars, tempo, "metal",
                        mode="E", start_bar=1, use_markers=False, full_song=False,
                        add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                        harmony_color_mode="color_layer_v1", ignore_source_chords=True,
                        lead_harmony_checkpoint=locked_ckpt_path,
                    )
                else:
                    band_cover.write_source_aware_cover(
                        out_mid, base_planner, mel_mid, mel_parts, lead_key, mel_lead, total_bars, tempo, "metal",
                        mode="E", start_bar=1, use_markers=False, full_song=False,
                        add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                        harmony_color_mode="color_layer_v1", ignore_source_chords=True,
                        harmony_override=pred_seq,
                    )

                gen_mid = MidiFile(out_mid)
                gen_parts = read_parts(out_mid.read_bytes())
                gen_ch = source_harmony(gen_mid, gen_parts, None, n_slots, use_markers=False)
                gen_lead_key = next((k for k in gen_parts if k[3] == "lead"), None)
                lead_ok = (gen_lead_key is not None) and (monophonic(gen_parts[gen_lead_key]) == mel_lead)

                cov_36 = np.full(n_slots, -1, dtype=np.int64)
                s_r_val = s_r_hit = s_mm_val = s_mm_hit = 0
                s_pred_ok = s_pred_pres = s_cov_eq_pred = 0
                for sl in range(n_slots):
                    gc = gen_ch[sl]
                    if gc is not None:
                        q_gc = quality(gc)
                        q_i = 0 if q_gc == "major" else (1 if q_gc == "minor" else 2)
                        cov_36[sl] = 3 * int(gc.root) + q_i
                    gr = int(gold_roots[sl])
                    gmm = int(gold_mm[sl])
                    p36 = int(pred_seq[sl])
                    if gr >= 0:
                        s_r_val += 1
                        if gc is not None and int(gc.root) == gr:
                            s_r_hit += 1
                    if gmm >= 0:
                        s_mm_val += 1
                        if cov_36[sl] == gmm:
                            s_mm_hit += 1
                        if cov_36[sl] == p36:
                            s_cov_eq_pred += 1
                        if p36 == gmm:
                            s_pred_ok += 1
                            if cov_36[sl] == gmm:
                                s_pred_pres += 1

                a = agg[mname]
                a["n_songs"] += 1
                a["total_slots"] += n_slots
                a["valid_root"] += s_r_val
                a["correct_root"] += s_r_hit
                a["valid_mm"] += s_mm_val
                a["correct_mm"] += s_mm_hit
                a["pred_correct_mm_total"] += s_pred_ok
                a["pred_correct_preserved_in_cover"] += s_pred_pres
                a["cover_matches_pred_mm"] += s_cov_eq_pred
                a["pred_valid_mm"] += s_mm_val
                if lead_ok:
                    a["lead_exact"] += 1
                if s_r_val:
                    a["song_root"].append(s_r_hit / s_r_val)
                if s_mm_val:
                    a["song_mm"].append(s_mm_hit / s_mm_val)
                mmm = gold_mm >= 0
                f0 = chord_change_f1(cov_36, gold_mm, mmm, tol=0)
                f1 = chord_change_f1(cov_36, gold_mm, mmm, tol=1)
                a["exact_tp"] += f0["tp"]; a["exact_p"] += f0["pred_changes"]; a["exact_g"] += f0["gold_changes"]
                a["tol1_tp"] += f1["tp"]; a["tol1_p"] += f1["pred_changes"]; a["tol1_g"] += f1["gold_changes"]
                a["per_song"].append({
                    "piece_id": pid, "artist": song["artist"], "name": song["name"],
                    "valid_mm": s_mm_val, "cover_correct_mm": s_mm_hit,
                    "pred_correct_mm": s_pred_ok, "preserved_correct_mm": s_pred_pres,
                    "cover_mm_acc": round(s_mm_hit / max(1, s_mm_val), 4),
                    "cover_root_acc": round(s_r_hit / max(1, s_r_val), 4),
                })

    summary = {}
    for mname, a in agg.items():
        summary[mname] = {
            "n_songs": a["n_songs"],
            "total_slots": a["total_slots"],
            "valid_majmin_slots": a["valid_mm"],
            "majmin_coverage": round(a["valid_mm"] / max(1, a["total_slots"]), 4),
            "cover_root_macro": round(float(np.mean(a["song_root"])), 4) if a["song_root"] else None,
            "cover_root_micro": round(a["correct_root"] / max(1, a["valid_root"]), 4),
            "cover_majmin_macro": round(float(np.mean(a["song_mm"])), 4) if a["song_mm"] else None,
            "cover_majmin_micro": round(a["correct_mm"] / max(1, a["valid_mm"]), 4),
            "cover_correct_over_valid_mm": f"{a['correct_mm']}/{a['valid_mm']}",
            "correct_pred_preserved_in_cover": f"{a['pred_correct_preserved_in_cover']}/{a['pred_correct_mm_total']}",
            "correct_pred_preservation_rate": round(a["pred_correct_preserved_in_cover"] / max(1, a["pred_correct_mm_total"]), 4),
            "cover_fidelity_to_pred_rate": round(a["cover_matches_pred_mm"] / max(1, a["pred_valid_mm"]), 4),
            "cover_exact_change_f1": round(2 * a["exact_tp"] / max(1, a["exact_p"] + a["exact_g"]), 4),
            "cover_tol1_change_f1": round(2 * a["tol1_tp"] / max(1, a["tol1_p"] + a["tol1_g"]), 4),
            "lead_exact": f"{a['lead_exact']}/{a['n_songs']}",
            "per_song": a["per_song"],
        }
    return summary


def main() -> int:
    t0 = time.perf_counter()
    assert sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    val_songs, test_songs = full["val"], full["test"]

    stage2_rep = json.loads((OUT / "stage2_val_candidates_report.json").read_text(encoding="utf-8"))
    locked_ckpt = Path(stage2_rep["locked_winner_on_val"]["checkpoint"])
    locked_model, locked_dec, locked_meta = load_lead_harmony_checkpoint(locked_ckpt)
    locked_model = locked_model.to(device).eval()

    cand_a_dec = ChordSequenceDecoder.from_dict(json.loads((OUT / "cand_a_decoder.json").read_text(encoding="utf-8")))
    h1_planner = band_cover.load_planner(H1_CKPT).to(device).eval()
    base_planner_cpu = band_cover.load_planner(CLEAN_CKPT).cpu().eval()
    h1_planner_cpu = band_cover.load_planner(H1_CKPT).cpu().eval()

    # 1. Verify exact 0.0 groove drift (BandPlanner clean_v2 untouched!)
    # Compare groove output from base_planner_cpu before & after calling predict_lead_only_harmony_36
    sample_lead = val_songs[0]["lead"]
    sample_bars = min(16, val_songs[0]["bars"])
    _, g_before = band_cover.plan(base_planner_cpu, sample_lead, sample_bars, "metal")
    _ = predict_lead_only_harmony_36(sample_lead, sample_bars, locked_model, locked_dec, device=device)
    _, g_after = band_cover.plan(base_planner_cpu, sample_lead, sample_bars, "metal")
    max_groove_diff = float(np.max(np.abs(g_before - g_after)))
    assert max_groove_diff == 0.0

    # 2. Predictions on VAL (H1_36, Cand A, Cand B raw, Locked Winner)
    val_h1_lp36 = [h1_full_song_logprobs(h1_planner, s["lead"], s["bars"], device) for s in val_songs]
    val_pred_h1 = [lp.argmax(-1) for lp in val_h1_lp36]
    val_pred_a = [chord24_to_36(cand_a_dec.decode(chord36_to_24(lp), s["feats"])) for lp, s in zip(val_h1_lp36, val_songs)]
    val_b_lp24 = predict_model_logp24(locked_model, val_songs, device)
    val_pred_b = [chord24_to_36(lp.argmax(-1)) for lp in val_b_lp24]
    val_pred_locked = [
        chord24_to_36(locked_dec.decode(lp, s["feats"])) if locked_dec is not None else chord24_to_36(lp.argmax(-1))
        for lp, s in zip(val_b_lp24, val_songs)
    ]

    # 3. Single locked RE-COMPARISON ("yeniden kıyas") on separated TEST (86 songs)!
    test_h1_lp36 = [h1_full_song_logprobs(h1_planner, s["lead"], s["bars"], device) for s in test_songs]
    test_pred_h1 = [lp.argmax(-1) for lp in test_h1_lp36]
    test_pred_a = [chord24_to_36(cand_a_dec.decode(chord36_to_24(lp), s["feats"])) for lp, s in zip(test_h1_lp36, test_songs)]
    test_b_lp24 = predict_model_logp24(locked_model, test_songs, device)
    test_pred_b = [chord24_to_36(lp.argmax(-1)) for lp in test_b_lp24]
    test_pred_locked = [
        chord24_to_36(locked_dec.decode(lp, s["feats"])) if locked_dec is not None else chord24_to_36(lp.argmax(-1))
        for lp, s in zip(test_b_lp24, test_songs)
    ]

    pred_val_report = {
        "H1_raw_36": eval_preds_summary(val_songs, val_pred_h1),
        "Cand_A_H1_Viterbi_Key": eval_preds_summary(val_songs, val_pred_a),
        "Cand_B_LeadHarmonyNet_Raw": eval_preds_summary(val_songs, val_pred_b),
        "Locked_v3": eval_preds_summary(val_songs, val_pred_locked),
    }
    pred_test_recomp = {
        "note": "YENİDEN KIYAS (re-comparison): POP909 test split (86 songs) was previously reported for H1. Locked candidate was chosen strictly on val.",
        "H1_raw_36": diagnose_full_song_errors(test_songs, test_pred_h1),
        "Cand_A_H1_Viterbi_Key": eval_preds_summary(test_songs, test_pred_a),
        "Cand_B_LeadHarmonyNet_Raw": eval_preds_summary(test_songs, test_pred_b),
        "Locked_v3": diagnose_full_song_errors(test_songs, test_pred_locked),
    }

    # 4. Cover Output Preservation on strictly melody-only MIDIs (VAL & TEST re-comparison)
    print("[Step 3] Generating melody-only covers on VAL (86 songs)...", flush=True)
    cover_val = eval_melody_only_cover_output(
        val_songs,
        {
            "H1_plan_default": val_pred_h1,
            "Cand_A_override": val_pred_a,
            "Locked_v3_cli_path": val_pred_locked,
        },
        base_planner_cpu, h1_planner_cpu, locked_ckpt, OUT / "val_melody_only_covers", max_bars=16,
    )
    print("[Step 3] Generating melody-only covers on TEST re-comparison (86 songs)...", flush=True)
    cover_test = eval_melody_only_cover_output(
        test_songs,
        {
            "H1_plan_default": test_pred_h1,
            "Cand_A_override": test_pred_a,
            "Locked_v3_cli_path": test_pred_locked,
        },
        base_planner_cpu, h1_planner_cpu, locked_ckpt, OUT / "test_melody_only_covers", max_bars=16,
    )

    # Save per-song CSV for TEST re-comparison (Locked_v3 vs H1 prediction & cover)
    with (OUT / "test_recomparison_per_song.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "piece_id", "artist", "name", "bars", "valid_mm_full",
            "h1_pred_root", "locked_pred_root", "h1_pred_mm", "locked_pred_mm",
            "h1_cover_mm_16b", "locked_cover_mm_16b", "locked_cover_pres_rate_16b",
        ])
        cov_h1_by_pid = {r["piece_id"]: r for r in cover_test["H1_plan_default"]["per_song"]}
        cov_lk_by_pid = {r["piece_id"]: r for r in cover_test["Locked_v3_cli_path"]["per_song"]}
        for s, ph1, plk in zip(test_songs, test_pred_h1, test_pred_locked):
            rm, mmm = s["roots"] >= 0, s["majmin"] >= 0
            r_h1 = round(float((ph1[rm] // 3 == s["roots"][rm]).mean()), 4) if rm.any() else None
            r_lk = round(float((plk[rm] // 3 == s["roots"][rm]).mean()), 4) if rm.any() else None
            m_h1 = round(float((ph1[mmm] == s["majmin"][mmm]).mean()), 4) if mmm.any() else None
            m_lk = round(float((plk[mmm] == s["majmin"][mmm]).mean()), 4) if mmm.any() else None
            ch1 = cov_h1_by_pid.get(s["piece_id"], {})
            clk = cov_lk_by_pid.get(s["piece_id"], {})
            pr = round(clk.get("preserved_correct_mm", 0) / max(1, clk.get("pred_correct_mm", 1)), 4) if clk.get("pred_correct_mm") else None
            w.writerow([
                s["piece_id"], s["artist"], s["name"], s["bars"], int(mmm.sum()),
                r_h1, r_lk, m_h1, m_lk, ch1.get("cover_mm_acc"), clk.get("cover_mm_acc"), pr,
            ])

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "elapsed_s": elapsed,
        "locked_variant": stage2_rep["locked_winner_on_val"]["name"],
        "locked_checkpoint": str(locked_ckpt),
        "locked_checkpoint_sha256": sha256_file(locked_ckpt),
        "clean_planner_checkpoint": str(CLEAN_CKPT),
        "clean_planner_sha256": EXPECTED_CLEAN_SHA,
        "max_abs_groove_logit_diff": max_groove_diff,
        "single_ground_truth_caveat": "All scores evaluate each half-bar slot against a single POP909-CL gold chord label; musically plausible alternative chords are not credited in the primary score.",
        "prediction_val": pred_val_report,
        "prediction_test_recomparison": pred_test_recomp,
        "cover_output_val": {k: {kk: vv for kk, vv in v.items() if kk != "per_song"} for k, v in cover_val.items()},
        "cover_output_test_recomparison": {k: {kk: vv for kk, vv in v.items() if kk != "per_song"} for k, v in cover_test.items()},
    }
    (OUT / "stage3_prediction_and_cover_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 3A: PREDICTION (TEST RE-COMPARISON / YENİDEN KIYAS, 86 SONGS) ===")
    for k in ("H1_raw_36", "Cand_A_H1_Viterbi_Key", "Cand_B_LeadHarmonyNet_Raw", "Locked_v3"):
        d = pred_test_recomp[k]
        print(
            f"  {k:28s}: root_macro={d['root_acc_macro']} mm_macro={d['majmin_acc_macro']} "
            f"mm_micro={d['majmin_acc_micro']} ({d['majmin_correct_over_valid']}) "
            f"exact_chgF1={d['exact_chord_change_f1']} tol1_chgF1={d['tol1_chord_change_f1']}"
        )
    print("\n=== STAGE 3B: MELODY-ONLY COVER OUTPUT (TEST RE-COMPARISON, 86 SONGS x 16 BARS) ===")
    for k, d in report["cover_output_test_recomparison"].items():
        print(
            f"  {k:22s}: cover_root={d['cover_root_macro']} cover_mm={d['cover_majmin_macro']} ({d['cover_correct_over_valid_mm']}) "
            f"pres_rate={d['correct_pred_preservation_rate']} ({d['correct_pred_preserved_in_cover']}) "
            f"fidelity={d['cover_fidelity_to_pred_rate']} lead={d['lead_exact']}"
        )
    print(f"Groove max abs diff: {max_groove_diff} | Elapsed: {elapsed}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
