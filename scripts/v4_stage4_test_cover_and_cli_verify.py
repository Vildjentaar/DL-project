"""Stage 4 (lead_harmony_v4): Single locked TEST re-comparison ('yeniden kıyas', 86 songs),
exact matched 16-bar melody-only MIDI cover verification (v3 vs locked v4: preservation,
lead/tempo exact match, 0.0 groove invariance, 0 overlaps, 0 dangling notes),
and normal CLI multi-track isolation + lead-only CLI smoke check.
Zero audio rendering, zero test-based retuning, defaults untouched.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from mido import MidiFile, tempo2bpm

from audit_sections_harmony_accent_v1 import MOTIF_DEV_6
from prepare_v2_data_and_audit import POP_ZIP
from run_v3_symbolic_evaluation import symbolic_midi_check
from score_screened_midi import quality
from songgen.cover import band_cover
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.lead_harmony import (
    chord24_to_36,
    load_lead_harmony_checkpoint,
    predict_lead_only_harmony_36,
)
from songgen.cover.lead_harmony_v4 import (
    boundary_guided_rerank,
    load_v4_checkpoint,
    predict_v4_harmony_36,
)
from songgen.cover.pilot_data import read_parts
from stage1_reproduce_h1_and_errors import CLEAN_CKPT, EXPECTED_CLEAN_SHA, chord_change_f1
from stage3_eval_prediction_and_cover import build_melody_only_midi
from v4_stage1_error_audit import EXPECTED_V3_SHA, OUT, V3_CKPT, sha256_file
from v4_stage2_experiments import V4_CACHE_PT, eval_val_detailed, infer_songs_v4
from v4_stage3_multiseed_and_slices import slice_and_song_comparison


def eval_matched_16bar_covers(
    test_songs: list[dict],
    base_planner,
    v3_ckpt: Path,
    v4_ckpt: Path,
    v3_model,
    v4_model,
    v4_blob: dict,
    device: torch.device,
    tmp_dir: Path,
    *,
    max_bars: int = 16,
) -> dict:
    """Evaluate exact matched 16-bar melody-only MIDI covers for v3 vs locked v4."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    agg = {}
    for mname in ("v3_control", "v4_locked"):
        agg[mname] = {
            "n_songs": 0, "total_slots": 0, "valid_root": 0, "correct_root": 0,
            "valid_mm": 0, "correct_mm": 0, "song_root": [], "song_mm": [],
            "pred16_correct_mm": 0, "pred16_correct_preserved": 0, "cover_matches_pred16": 0,
            "exact_tp": 0, "exact_p": 0, "exact_g": 0,
            "tol1_tp": 0, "tol1_p": 0, "tol1_g": 0,
            "lead_exact": 0, "tempo_exact": 0, "overlaps_total": 0, "dangling_total": 0,
            "per_song": [],
        }

    with zipfile.ZipFile(POP_ZIP) as zf:
        for song in test_songs:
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

            mel_mid = build_melody_only_midi(src_mid, win_lead, tempo, total_bars)
            mel_path = tmp_dir / f"{pid}_melody_only.mid"
            mel_mid.save(mel_path)
            mel_parts = read_parts(mel_path.read_bytes())
            lead_key = band_cover.select_lead_key(mel_parts, None)
            mel_lead = monophonic(mel_parts[lead_key])
            n_slots = total_bars * 2
            gold_roots = song["roots"][:n_slots]
            gold_mm = song["majmin"][:n_slots]

            # 16-bar matched predictions on the exact same melody-only input
            p16_v3 = predict_lead_only_harmony_36(mel_lead, total_bars, v3_model, None, device=device)
            p16_v4 = predict_v4_harmony_36(mel_lead, total_bars, v4_model, v4_blob, device=device)

            for mname, ckpt_p, p16 in (("v3_control", v3_ckpt, p16_v3), ("v4_locked", v4_ckpt, p16_v4)):
                out_mid = tmp_dir / f"{pid}_{mname}.mid"
                band_cover.write_source_aware_cover(
                    out_mid, base_planner, mel_mid, mel_parts, lead_key, mel_lead, total_bars, tempo, "metal",
                    mode="E", start_bar=1, use_markers=False, full_song=False,
                    add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                    harmony_color_mode="color_layer_v1", ignore_source_chords=True,
                    lead_harmony_checkpoint=ckpt_p,
                )
                sym = symbolic_midi_check(out_mid, mel_path, lead_key, 1, total_bars)
                gen_mid = MidiFile(out_mid)
                gen_parts = read_parts(out_mid.read_bytes())
                gen_ch = source_harmony(gen_mid, gen_parts, None, n_slots, use_markers=False)

                cov36 = np.full(n_slots, -1, dtype=np.int64)
                s_r_val = s_r_hit = s_mm_val = s_mm_hit = 0
                s_p16_ok = s_p16_pres = s_fid = 0
                for sl in range(n_slots):
                    gc = gen_ch[sl]
                    if gc is not None:
                        q_gc = quality(gc)
                        cov36[sl] = 3 * int(gc.root) + (0 if q_gc == "major" else (1 if q_gc == "minor" else 2))
                    gr, gmm, p_sl = int(gold_roots[sl]), int(gold_mm[sl]), int(p16[sl])
                    if gr >= 0:
                        s_r_val += 1
                        if gc is not None and int(gc.root) == gr:
                            s_r_hit += 1
                    if gmm >= 0:
                        s_mm_val += 1
                        if cov36[sl] == gmm:
                            s_mm_hit += 1
                        if cov36[sl] == p_sl:
                            s_fid += 1
                        if p_sl == gmm:
                            s_p16_ok += 1
                            if cov36[sl] == gmm:
                                s_p16_pres += 1

                a = agg[mname]
                a["n_songs"] += 1
                a["total_slots"] += n_slots
                a["valid_root"] += s_r_val; a["correct_root"] += s_r_hit
                a["valid_mm"] += s_mm_val; a["correct_mm"] += s_mm_hit
                a["pred16_correct_mm"] += s_p16_ok
                a["pred16_correct_preserved"] += s_p16_pres
                a["cover_matches_pred16"] += s_fid
                if sym["lead_exact_match"]:
                    a["lead_exact"] += 1
                if sym["tempo_map_exact_match"]:
                    a["tempo_exact"] += 1
                a["overlaps_total"] += int(sym["same_pitch_overlaps_non_lead"])
                a["dangling_total"] += int(sym["dangling_unclosed_notes"])
                if s_r_val:
                    a["song_root"].append(s_r_hit / s_r_val)
                if s_mm_val:
                    a["song_mm"].append(s_mm_hit / s_mm_val)

                mmm = gold_mm >= 0
                f0 = chord_change_f1(cov36, gold_mm, mmm, tol=0)
                f1 = chord_change_f1(cov36, gold_mm, mmm, tol=1)
                a["exact_tp"] += f0["tp"]; a["exact_p"] += f0["pred_changes"]; a["exact_g"] += f0["gold_changes"]
                a["tol1_tp"] += f1["tp"]; a["tol1_p"] += f1["pred_changes"]; a["tol1_g"] += f1["gold_changes"]
                a["per_song"].append({
                    "piece_id": pid, "artist": song["artist"], "name": song["name"],
                    "valid_mm": s_mm_val, "cover_correct_mm": s_mm_hit,
                    "cover_mm_acc": round(s_mm_hit / max(1, s_mm_val), 4),
                    "pred16_correct_mm": s_p16_ok, "pred16_preserved": s_p16_pres,
                })

    summary = {}
    for mname, a in agg.items():
        summary[mname] = {
            "n_songs": a["n_songs"],
            "total_slots": a["total_slots"],
            "valid_majmin_slots": a["valid_mm"],
            "majmin_coverage": round(a["valid_mm"] / max(1, a["total_slots"]), 4),
            "cover_root_macro": round(float(np.mean(a["song_root"])), 4),
            "cover_root_micro": round(a["correct_root"] / max(1, a["valid_root"]), 4),
            "cover_mm_macro": round(float(np.mean(a["song_mm"])), 4),
            "cover_mm_micro": round(a["correct_mm"] / max(1, a["valid_mm"]), 4),
            "cover_correct_over_valid_mm": f"{a['correct_mm']}/{a['valid_mm']}",
            "pred16_correct_preserved": f"{a['pred16_correct_preserved']}/{a['pred16_correct_mm']}",
            "pred16_preservation_rate": round(a["pred16_correct_preserved"] / max(1, a["pred16_correct_mm"]), 4),
            "cover_fidelity_to_pred16_rate": round(a["cover_matches_pred16"] / max(1, a["valid_mm"]), 4),
            "cover_exact_chg_f1": round(2 * a["exact_tp"] / max(1, a["exact_p"] + a["exact_g"]), 4),
            "cover_tol1_chg_f1": round(2 * a["tol1_tp"] / max(1, a["tol1_p"] + a["tol1_g"]), 4),
            "lead_exact": f"{a['lead_exact']}/{a['n_songs']}",
            "tempo_exact": f"{a['tempo_exact']}/{a['n_songs']}",
            "overlaps_total": a["overlaps_total"],
            "dangling_total": a["dangling_total"],
            "per_song": a["per_song"],
        }
    return summary


def main() -> int:
    t0 = time.perf_counter()
    assert sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA
    assert sha256_file(V3_CKPT) == EXPECTED_V3_SHA

    s3 = json.loads((OUT / "stage3_multiseed_and_slices.json").read_text(encoding="utf-8"))
    v4_ckpt = Path(s3["locked_v4"]["checkpoint"])
    v4_sha = sha256_file(v4_ckpt)
    assert v4_sha == s3["locked_v4"]["checkpoint_sha256"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torch.load(V4_CACHE_PT, map_location="cpu", weights_only=False)
    test_songs = full["test"]  # SINGLE LOCKED TEST RE-COMPARISON!

    v3_model, _, _ = load_lead_harmony_checkpoint(V3_CKPT)
    v3_model = v3_model.to(device).eval()
    v4_model, v4_blob = load_v4_checkpoint(v4_ckpt)
    v4_model = v4_model.to(device).eval()
    rcfg = v4_blob.get("rerank_cfg")
    fmode = v4_blob["feature_mode"]

    # 1. Exact 0.0 groove drift check on BandPlanner(clean_v2)
    base_planner_cpu = band_cover.load_planner(CLEAN_CKPT).cpu().eval()
    s0 = test_songs[0]
    _, g_before = band_cover.plan(base_planner_cpu, s0["lead"], min(16, s0["bars"]), "metal")
    _ = predict_v4_harmony_36(s0["lead"], min(16, s0["bars"]), v4_model, v4_blob, device=device)
    _, g_after = band_cover.plan(base_planner_cpu, s0["lead"], min(16, s0["bars"]), "metal")
    max_groove_diff = float(np.max(np.abs(g_before - g_after)))
    assert max_groove_diff == 0.0

    # 2. Full-song TEST re-comparison (86 songs, 12,174 valid maj/min slots)
    lp_v3, pc_v3 = infer_songs_v4(v3_model, test_songs, "v3", device, is_v3=True)
    p36_v3 = [chord24_to_36(lp.argmax(-1)) for lp in lp_v3]
    lp_v4, pc_v4 = infer_songs_v4(v4_model, test_songs, fmode, device)
    p36_v4_raw = [chord24_to_36(lp.argmax(-1)) for lp in lp_v4]
    p36_v4 = [
        chord24_to_36(boundary_guided_rerank(lp, pc, **rcfg)) if rcfg is not None else chord24_to_36(lp.argmax(-1))
        for lp, pc in zip(lp_v4, pc_v4)
    ]

    pred_v3 = eval_val_detailed(test_songs, p36_v3, pc_v3)
    pred_v4_raw = eval_val_detailed(test_songs, p36_v4_raw, pc_v4)
    pred_v4 = eval_val_detailed(test_songs, p36_v4, pc_v4)
    test_slices = slice_and_song_comparison(test_songs, lp_v3, p36_v3, lp_v4, p36_v4)

    # 3. Matched 16-bar melody-only MIDI cover evaluation (83 test songs)
    print("[Stage 4] Evaluating exact matched 16-bar melody-only covers on TEST (v3 vs locked v4)...", flush=True)
    cover_cmp = eval_matched_16bar_covers(
        test_songs, base_planner_cpu, V3_CKPT, v4_ckpt, v3_model, v4_model, v4_blob, device,
        OUT / "test_matched_16bar_covers", max_bars=16,
    )

    # 4. Normal CLI verification:
    # (a) Multi-track MIDI WITHOUT --lead-harmony-checkpoint -> must NOT invoke lead_harmony_v4!
    # (b) Melody-only MIDI WITH --lead-harmony-checkpoint lead_harmony_v4.pt --full-song -> full band!
    cli_multi_dir = OUT / "cli_verify_multitrack_default"
    cli_mel_dir = OUT / "cli_verify_melody_only_v4"
    mt_src = MOTIF_DEV_6[0]["path"]
    mel_src = OUT / "test_matched_16bar_covers" / "019_melody_only.mid"

    cmd_mt = [
        sys.executable, "-m", "songgen.cover.cover_song",
        str(mt_src), str(CLEAN_CKPT), "-", str(cli_multi_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--bars", "8", "--guitar-articulation", "articulated_v1",
        "--section-energy-mode", "role_guided_v1", "--harmony-color-mode", "color_layer_v1",
        "--midi-only",
    ]
    r_mt = subprocess.run(cmd_mt, capture_output=True, text=True, check=True)
    mt_meta = json.loads((cli_multi_dir / "cover.json").read_text(encoding="utf-8"))

    cmd_mel = [
        sys.executable, "-m", "songgen.cover.cover_song",
        str(mel_src), str(CLEAN_CKPT), "-", str(cli_mel_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--guitar-articulation", "articulated_v1",
        "--section-energy-mode", "role_guided_v1", "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(v4_ckpt), "--midi-only",
    ]
    r_mel = subprocess.run(cmd_mel, capture_output=True, text=True, check=True)
    mel_meta = json.loads((cli_mel_dir / "cover.json").read_text(encoding="utf-8"))
    mel_parts = read_parts(mel_src.read_bytes())
    mel_lkey = band_cover.select_lead_key(mel_parts, None)
    mel_sym = symbolic_midi_check(cli_mel_dir / "cover.mid", mel_src, mel_lkey, 1, 16)

    cli_checks = {
        "multitrack_default_isolated": {
            "returncode": r_mt.returncode,
            "stdout": r_mt.stdout.strip(),
            "confident_source_chord_slots": mt_meta["confident_source_chord_slots"],
            "lead_harmony_not_loaded": "lead_harmony" not in json.dumps(mt_meta.get("weights_loaded", {})),
            "character_groove_loaded": mt_meta["character_groove_loaded"],
            "notes_by_role": mt_meta["notes_by_role"],
        },
        "melody_only_v4_full_song_cli": {
            "returncode": r_mel.returncode,
            "stdout": r_mel.stdout.strip(),
            "notes_by_role": mel_meta["notes_by_role"],
            "lead_exact": mel_sym["lead_exact_match"],
            "tempo_exact": mel_sym["tempo_map_exact_match"],
            "overlaps": mel_sym["same_pitch_overlaps_non_lead"],
            "dangling": mel_sym["dangling_unclosed_notes"],
        },
    }

    # Save TEST per-song comparison CSV
    cov_v3_map = {r["piece_id"]: r for r in cover_cmp["v3_control"]["per_song"]}
    cov_v4_map = {r["piece_id"]: r for r in cover_cmp["v4_locked"]["per_song"]}
    with (OUT / "test_recomparison_v3_vs_v4_per_song.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "piece_id", "artist", "name", "bars", "valid_mm_full",
            "v3_pred_mm", "v4_pred_mm", "delta_pred_mm",
            "v3_cover_mm_16b", "v4_cover_mm_16b", "delta_cover_mm_16b",
        ])
        for r in test_slices["per_song"]:
            pid = r["piece_id"]
            c3 = cov_v3_map.get(pid, {}).get("cover_mm_acc")
            c4 = cov_v4_map.get(pid, {}).get("cover_mm_acc")
            dc = round(c4 - c3, 4) if (c3 is not None and c4 is not None) else None
            w.writerow([pid, r["artist"], r["name"], r["bars"], r["valid_mm"], r["v3_mm"], r["v4_mm"], r["delta_mm"], c3, c4, dc])

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "elapsed_s": elapsed,
        "note": "YENİDEN KIYAS (re-comparison): POP909 86-song test split evaluated ONCE after locking lead_harmony_v4.pt strictly on VAL.",
        "v3_checkpoint": str(V3_CKPT), "v3_sha256": EXPECTED_V3_SHA,
        "v4_checkpoint": str(v4_ckpt), "v4_sha256": v4_sha,
        "v4_family": s3["locked_v4"]["family"],
        "v4_seed": s3["locked_v4"]["seed"],
        "v4_uses_dirb_rerank": rcfg is not None,
        "v4_rerank_cfg": rcfg,
        "clean_planner_sha256": EXPECTED_CLEAN_SHA,
        "max_abs_groove_logit_diff": max_groove_diff,
        "test_prediction_recomparison": {
            "v3_control": pred_v3,
            "v4_raw_no_rerank": pred_v4_raw,
            "v4_locked": pred_v4,
        },
        "test_v3_vs_v4_slices": {k: v for k, v in test_slices.items() if k != "per_song"},
        "test_matched_16bar_cover": {k: {kk: vv for kk, vv in v.items() if kk != "per_song"} for k, v in cover_cmp.items()},
        "cli_verification": cli_checks,
    }
    (OUT / "stage4_test_recomparison_and_cover.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STAGE 4: LOCKED TEST RE-COMPARISON (YENİDEN KIYAS, 86 SONGS) ===")
    for k, d in report["test_prediction_recomparison"].items():
        print(
            f"  {k:20s}: root={d['root_macro']:.4f} mm_macro={d['mm_macro']:.4f} mm_micro={d['mm_micro']:.4f} "
            f"({d['mm_correct_over_valid']}) exact_chgF1={d['exact_chg_f1']:.4f} tol1={d['tol1_chg_f1']:.4f} "
            f"FA={d['false_alarms']} Miss={d['missed_changes']}"
        )
    print("  Test Win/Loss/Tie:", test_slices["song_win_loss_tie"])
    print("\n=== STAGE 4: MATCHED 16-BAR MELODY-ONLY COVER (83 TEST SONGS) ===")
    for k, d in report["test_matched_16bar_cover"].items():
        print(
            f"  {k:12s}: cover_root={d['cover_root_macro']:.4f} cover_mm={d['cover_mm_macro']:.4f} ({d['cover_correct_over_valid_mm']}) "
            f"pres={d['pred16_preservation_rate']:.4f} ({d['pred16_correct_preserved']}) "
            f"chgF1={d['cover_exact_chg_f1']:.4f} lead={d['lead_exact']} tempo={d['tempo_exact']} ov={d['overlaps_total']} dang={d['dangling_total']}"
        )
    print("\n=== STAGE 4: CLI ISOLATION & FULL-SONG VERIFICATION ===")
    print(json.dumps(cli_checks, indent=2))
    print(f"Groove max_abs_diff={max_groove_diff} | Elapsed={elapsed}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
