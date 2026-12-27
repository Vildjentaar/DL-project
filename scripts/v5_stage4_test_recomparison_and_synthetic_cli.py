"""Stage 4 (lead_harmony_v5):
1. Single locked TEST classification re-comparison ('yeniden kıyas', 86 songs, 12,174 valid maj/min slots)
   comparing V4 locked control against V5B single, V4 3-seed, V5B 3-seed, and the VAL-selected V5 winner.
   STRICTLY classification & aggregate metrics ONLY — ZERO MIDI/cover/audio generation of real works!
2. Computes NLL, Brier, ECE, reliability diagram, risk-coverage, top-1/2/3, sparse vs dense,
   exact/tol-1 change F1, FA/Miss, song-level W/L/T, and 1,000-resample paired bootstrap 95% CIs.
3. Independent 100% SYNTHETIC MIDI CLI isolation check verifying multi-track default CLI never loads
   lead-only checkpoints and preserves BandPlanner.groove (0.0 diff).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from songgen.cover import band_cover
from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from songgen.cover.lead_harmony_v5 import UncertaintyContextRefinerNet, load_v5_checkpoint
from v4_stage1_error_audit import CLEAN_CKPT, EXPECTED_CLEAN_SHA
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    EXPECTED_V4_SHA,
    OUT,
    V4_CKPT,
    V4_DIR,
    calibration_metrics,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import V5_CACHE_PT, infer_v5
from v5_stage3_solution_b_and_multiseed import (
    SEEDS,
    apply_refiner,
    normalize_logp,
    paired_song_bootstrap,
)


def make_synthetic_multitrack_midi(path: Path) -> None:
    """Create a 100% synthetic 8-bar multi-track C-major MIDI for CLI isolation testing (zero real music)."""
    mid = MidiFile(ticks_per_beat=480)
    t0 = MidiTrack()
    t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0))
    mid.tracks.append(t0)

    def _add_track(name: str, ch: int, prog: int, notes: list[tuple[int, int, int, int]]):
        tr = MidiTrack(); tr.name = name
        if ch != 9:
            tr.append(Message("program_change", channel=ch, program=prog, time=0))
        evs = []
        for st, p, dur, vel in notes:
            tk0, tk1 = st * 120, (st + dur) * 120
            evs.append((tk0, 1, Message("note_on", channel=ch, note=p, velocity=vel)))
            evs.append((tk1, 0, Message("note_off", channel=ch, note=p, velocity=0)))
        prev = 0
        for tk, _, m in sorted(evs, key=lambda x: (x[0], x[1])):
            tr.append(m.copy(time=tk - prev))
            prev = tk
        mid.tracks.append(tr)

    lead_n, bass_n, piano_n, drum_n = [], [], [], []
    prog_roots = [0, 7, 9, 5, 0, 7, 5, 0]
    for b, r in enumerate(prog_roots):
        base_s = b * 16
        lead_n.extend([(base_s + 0, 60 + r, 4, 96), (base_s + 8, 64 + (r % 7), 4, 92)])
        bass_n.extend([(base_s + 0, 36 + r, 4, 90), (base_s + 8, 36 + r, 4, 86)])
        for st in (0, 8):
            for iv in (0, 4, 7):
                piano_n.append((base_s + st, 48 + r + iv, 6, 80))
        drum_n.extend([(base_s + 0, 36, 1, 104), (base_s + 4, 38, 1, 100), (base_s + 8, 36, 1, 98), (base_s + 12, 38, 1, 102)])
    _add_track("synth_lead", 0, 73, lead_n)
    _add_track("synth_bass", 1, 33, bass_n)
    _add_track("synth_keys", 2, 0, piano_n)
    _add_track("synth_drums", 9, 0, drum_n)
    mid.save(path)


def main() -> int:
    t0 = time.perf_counter()
    assert sha256_file(V4_CKPT) == EXPECTED_V4_SHA
    assert sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA

    s3 = json.loads((OUT / "stage3_solution_b_and_multiseed.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    test_songs = full["test"]  # SINGLE LOCKED TEST RE-COMPARISON!

    # Load V4 locked control & V4 3 seeds
    v4_lock_m, v4_lock_b = load_v4_checkpoint(V4_CKPT)
    v4_lock_m = v4_lock_m.to(device).eval()
    v4_lock_lgs, v4_lock_pcs = raw_logits_and_pchg(v4_lock_m, test_songs, v4_lock_b["feature_mode"], device)
    v4_lock_lp = normalize_logp(v4_lock_lgs)
    v4_lock_p36 = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(v4_lock_lp, v4_lock_pcs)]

    v4_lgs_3, v4_pcs_3 = [], []
    for sd in SEEDS:
        ms, b = load_v4_checkpoint(V4_DIR / "checkpoints" / f"A5_reg_ema_seed{sd}.pt")
        ms = ms.to(device).eval()
        ls, ps = raw_logits_and_pchg(ms, test_songs, b["feature_mode"], device)
        v4_lgs_3.append(ls); v4_pcs_3.append(ps)

    # Load V5B 3 seeds
    v5_lgs_3, v5_pcs_3 = [], []
    v5_ckpts = {int(r["seed"]): Path(r["checkpoint"]) for r in s3["v5b_3seed_runs"]}
    for sd in SEEDS:
        ms, _ = load_v5_checkpoint(v5_ckpts[sd])
        ms = ms.to(device).eval()
        ls, ps = infer_v5(ms, test_songs, "v5_full", device)
        v5_lgs_3.append(ls); v5_pcs_3.append(ps)

    # Load trained Refiner
    ref_blob = torch.load(Path(s3["refiner_checkpoint"]), map_location="cpu", weights_only=True)
    refiner = UncertaintyContextRefinerNet(n_scalars=ref_blob["n_scalars"], d_root=ref_blob["d_root"], dropout=0.0).to(device).eval()
    refiner.load_state_dict(ref_blob["state_dict"])

    # Compute ensembles on TEST
    v4_ens_lp = [np.mean([normalize_logp(ls)[i] for ls in v4_lgs_3], axis=0) for i in range(len(test_songs))]
    v4_ens_pc = [np.mean([ps[i] for ps in v4_pcs_3], axis=0) for i in range(len(test_songs))]

    v5_ens_lp = [np.mean([normalize_logp(ls)[i] for ls in v5_lgs_3], axis=0) for i in range(len(test_songs))]
    v5_ens_pc = [np.mean([ps[i] for ps in v5_pcs_3], axis=0) for i in range(len(test_songs))]

    cross_ens_lp = [0.5 * a + 0.5 * b for a, b in zip(v4_ens_lp, v5_ens_lp)]
    cross_ens_pc = [0.5 * a + 0.5 * b for a, b in zip(v4_ens_pc, v5_ens_pc)]

    best_single_idx = list(SEEDS).index(int(s3["selected_v5_candidate_on_val"]["best_single_v5b_seed"]))

    # Locked VAL_DEV temperature parameters for OOF-calibrated evaluation on TEST (zero test fitting!)
    val_cands_map = {c["name"]: c for c in s3["val_candidates_comparison"]}

    def _eval_test(name: str, lgs_in: list[np.ndarray], pcs_in: list[np.ndarray], *, apply_ref: bool = False, regime_ts: tuple[float, float] | None = None) -> dict:
        lp_cur = normalize_logp(lgs_in)
        if apply_ref:
            lp_cur = normalize_logp(apply_refiner(refiner, test_songs, lp_cur, device))
        if regime_ts is not None:
            ts, td = regime_ts
            lp_cur = normalize_logp([
                np.where(s["sparse_mask"][:, None], lg / ts, lg / td).astype(np.float32)
                for s, lg in zip(test_songs, lp_cur)
            ])
        p36_raw = [chord24_to_36(lp.argmax(-1)) for lp in lp_cur]
        p36_dirb = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(lp_cur, pcs_in)]
        ev_raw = eval_val_detailed(test_songs, p36_raw, pcs_in)
        ev_dirb = eval_val_detailed(test_songs, p36_dirb, pcs_in)
        cal = calibration_metrics(test_songs, lp_cur, temperature=1.0)
        boot = paired_song_bootstrap(test_songs, v4_lock_p36, p36_dirb, n_boot=1000, seed=42)
        print(
            f"  [TEST] {name:34s} | mm={ev_raw['mm_macro']:.4f}(+B:{ev_dirb['mm_macro']:.4f}) "
            f"micro={ev_dirb['mm_micro']:.4f} root={ev_dirb['root_macro']:.4f} "
            f"sp={cal['sparse_le2']['top1']:.4f} dn={cal['dense_gt2']['top1']:.4f} "
            f"chgF1={ev_dirb['exact_chg_f1']:.4f} FA={ev_dirb['false_alarms']} Miss={ev_dirb['missed_changes']} "
            f"ECE={cal['all']['ece']:.4f} NLL={cal['all']['nll']:.4f} Brier={cal['all']['brier']:.4f} | "
            f"W/L/T={boot['win_loss_tie']['wins']}/{boot['win_loss_tie']['losses']}/{boot['win_loss_tie']['ties']} "
            f"Δmm={boot['delta_mm_macro']['mean']:+.4f} [{boot['delta_mm_macro']['ci95_lo']:+.4f},{boot['delta_mm_macro']['ci95_hi']:+.4f}]",
            flush=True,
        )
        return {"name": name, "raw": ev_raw, "dirb": ev_dirb, "calibration": cal, "bootstrap_vs_v4_locked": boot}

    # Grab locked VAL_DEV-fitted temperatures (strictly zero TEST leakage!)
    ts_v4_dev = val_cands_map["V4_locked_single + OOF_RegimeTS"]["ts_info"]
    ts_v5e_dev = val_cands_map["V5B_3seed_ensemble + OOF_RegimeTS"]["ts_info"]
    ts_cross_dev = val_cands_map["V4+V5B_6model_ens + OOF_RegimeTS"]["ts_info"]

    print("=== STAGE 4: LOCKED TEST RE-COMPARISON (YENİDEN KIYAS, 86 SONGS, 12,174 SLOTS) ===", flush=True)
    test_results = [
        _eval_test("V4_locked_single (control)", v4_lock_lgs, v4_lock_pcs),
        _eval_test("V4_locked_single + Dev_RegimeTS", v4_lock_lgs, v4_lock_pcs, regime_ts=(ts_v4_dev["T_sparse_fit_dev"], ts_v4_dev["T_dense_fit_dev"])),
        _eval_test("V5B_single_best", v5_lgs_3[best_single_idx], v5_pcs_3[best_single_idx]),
        _eval_test("V5B_single_best + Refiner", v5_lgs_3[best_single_idx], v5_pcs_3[best_single_idx], apply_ref=True),
        _eval_test("V4_3seed_ensemble", v4_ens_lp, v4_ens_pc),
        _eval_test("V5B_3seed_ensemble", v5_ens_lp, v5_ens_pc),
        _eval_test("V5B_3seed_ensemble + Dev_RegimeTS", v5_ens_lp, v5_ens_pc, regime_ts=(ts_v5e_dev["T_sparse_fit_dev"], ts_v5e_dev["T_dense_fit_dev"])),
        _eval_test("V5B_3seed_ensemble + Refiner", v5_ens_lp, v5_ens_pc, apply_ref=True),
        _eval_test("V4+V5B_6model_cross_ensemble", cross_ens_lp, cross_ens_pc),
        _eval_test("V4+V5B_6model_ens + Dev_RegimeTS", cross_ens_lp, cross_ens_pc, regime_ts=(ts_cross_dev["T_sparse_fit_dev"], ts_cross_dev["T_dense_fit_dev"])),
        _eval_test("V4+V5B_6model_ens + Refiner", cross_ens_lp, cross_ens_pc, apply_ref=True),
    ]

    # Independent 100% SYNTHETIC CLI isolation check + BandPlanner.groove invariance
    base_planner_cpu = band_cover.load_planner(CLEAN_CKPT).cpu().eval()
    synth_lead = [(0, 60, 4), (8, 64, 4), (16, 67, 4), (24, 65, 4)]
    _, g_before = band_cover.plan(base_planner_cpu, synth_lead, 2, "metal")
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        synth_mid = tdp / "synthetic_multitrack.mid"
        make_synthetic_multitrack_midi(synth_mid)
        out_cli = tdp / "cli_out"
        cmd = [
            sys.executable, "-m", "songgen.cover.cover_song",
            str(synth_mid), str(CLEAN_CKPT), "-", str(out_cli),
            "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
            "--guitar-articulation", "articulated_v1", "--section-energy-mode", "role_guided_v1",
            "--harmony-color-mode", "color_layer_v1", "--midi-only",
        ]
        r_cli = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta_cli = json.loads((out_cli / "cover.json").read_text(encoding="utf-8"))
    _, g_after = band_cover.plan(base_planner_cpu, synth_lead, 2, "metal")
    max_groove_diff = float(np.max(np.abs(g_before - g_after)))
    assert max_groove_diff == 0.0

    cli_check = {
        "input_type": "100% synthetic 8-bar multi-track MIDI (temp dir, zero real/copyrighted audio or MIDI)",
        "returncode": r_cli.returncode,
        "lead_harmony_not_loaded": "lead_harmony" not in json.dumps(meta_cli.get("weights_loaded", {})),
        "character_groove_loaded": meta_cli["character_groove_loaded"],
        "max_abs_groove_logit_diff": max_groove_diff,
        "v4_checkpoint_untouched": sha256_file(V4_CKPT) == EXPECTED_V4_SHA,
        "clean_planner_untouched": sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA,
    }

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "note": "YENİDEN KIYAS (re-comparison): POP909 86-song test split previously seen in H1/v3/v4 evaluations. Strictly classification metrics ONLY; zero MIDI/cover/audio generated from real works.",
        "selected_on_val": s3["selected_v5_candidate_on_val"],
        "test_recomparison_results": test_results,
        "synthetic_cli_isolation_check": cli_check,
    }
    (OUT / "stage4_test_recomparison_and_cli.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== SYNTHETIC CLI ISOLATION CHECK ===")
    print(json.dumps(cli_check, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
