"""Run and diagnose the clean D MP3 demos through scripts/Cover-Sarki.ps1 -CleanD.

Produces two clearly separated MP3 demos (never conflated as a same-recording quality comparison):
  (a) Controlled MIDI-rendered MP3 round-trip from Chumbawamba - Tubthumping (automatic + cache-hit re-run),
      with exact comparison against the ground-truth MIDI grid/chords.
  (b) Real studio MP3 functional demo on Josh_Woodward_Knock.mp3 (automatic, with HT Demucs vocal stem mixed
      time-aligned, Basic Pitch, Beat This, clean band_planner_clean_v2.pt + full-song D + solo), plus
      cache-hit verification and bar/second error diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile, tempo2bpm

import run_full_midi_demo as fmd
from songgen.cover.band_cover import select_lead_key
from songgen.cover.character import parse_chord, source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
OUT = H / "outputs/full_song_demo/mp3_demo"
CACHE = OUT / "_cache"
PS1 = H / "scripts/Cover-Sarki.ps1"
REAL_MP3 = M / r"cover_audio_pilot\inputs\Josh_Woodward_Knock.mp3"
TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"


def run_cover_sarki(input_path: Path, out_dir: Path, *, extra_args=()):
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File", str(PS1),
        "-InputPath", str(input_path),
        "-Style", "metal",
        "-Out", str(out_dir),
        "-CleanD",
        "-AddSolo",
        "-CacheDir", str(CACHE),
        *extra_args,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.time() - t0, 2)
    (out_dir / "ps1_run.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Cover-Sarki.ps1 failed ({proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    return {"command": " ".join(cmd), "duration_s": dt, "stdout_tail": proc.stdout.strip().splitlines()[-5:]}


def verify_clean_d_metadata(cover_json_path: Path) -> dict:
    meta = json.loads(cover_json_path.read_text(encoding="utf-8"))
    checks = {
        "pipeline_is_source_aware_D": meta.get("arrangement_pipeline") == "source_aware_D",
        "arrangement_mode_is_D": meta.get("arrangement_mode") == "D",
        "full_song_enabled": bool(meta.get("full_song")),
        "character_groove_loaded_false": meta.get("character_groove_loaded") is False,
        "arrangement_density_loaded_false": meta.get("arrangement_density_loaded") is False,
        "legacy_models_empty": meta.get("legacy_models_loaded") == [],
        "clean_planner_sha256_match": meta.get("weights_loaded", {}).get("band_planner", {}).get("sha256") == fmd.EXPECTED_CLEAN_SHA,
    }
    assert all(checks.values()), f"Clean D metadata check failed: {checks}"
    return checks


def diagnose_audio_analysis(cover_json_path: Path, out_dir: Path, *, ground_truth_mid: Path | None = None, gt_lead_track: int | None = None) -> dict:
    meta = json.loads(cover_json_path.read_text(encoding="utf-8"))
    an = meta["source_analysis"]
    beats = np.asarray(an["beats_seconds"], dtype=float)
    ibis = np.diff(beats)
    bpms = 60.0 / np.maximum(ibis, 1e-4)
    med_bpm = float(np.median(bpms))
    # Flag bars with tempo deviation > 5% from median
    tempo_outliers = []
    for b in range(meta["bars"]):
        bar_bpms = bpms[4 * b : 4 * (b + 1)]
        if len(bar_bpms):
            dev = float(np.max(np.abs(bar_bpms - med_bpm) / med_bpm))
            if dev > 0.05:
                tempo_outliers.append({"bar": b + 1, "start_s": round(float(beats[4 * b]), 2),
                                       "bar_bpm_min_max": [round(float(bar_bpms.min()), 1), round(float(bar_bpms.max()), 1)]})

    # Chord analysis: "N" slots and rapid 1-slot flip-flops (A -> B -> A)
    markers = an["chord_estimates"]
    n_slots = [i for i, m in enumerate(markers) if m == "N"]
    flips = []
    for i in range(1, len(markers) - 1):
        if markers[i] != markers[i - 1] and markers[i - 1] == markers[i + 1] and markers[i] != "N":
            flips.append({"bar": i // 2 + 1, "half": i % 2 + 1, "start_s": round(float(beats[2 * i]), 2),
                          "pattern": f"{markers[i-1]} -> {markers[i]} -> {markers[i+1]}"})

    # Vocal alignment check (if lead_audio preserved): compare vocal RMS vs backing RMS on voiced frames
    audio_info = meta.get("audio", {})
    qc = fmd.audio_qc(out_dir / "cover.wav")

    diag = {
        "bars": meta["bars"],
        "beat_tracker": an["beat_tracker"],
        "meter": an["meter"],
        "first_downbeat_s": round(float(an["first_downbeat_seconds"]), 3),
        "median_bpm": round(med_bpm, 2),
        "bpm_p05_p95": [round(float(np.percentile(bpms, 5)), 2), round(float(np.percentile(bpms, 95)), 2)],
        "tempo_outlier_bars_gt5pct_count": len(tempo_outliers),
        "tempo_outlier_bars_sample": tempo_outliers[:10],
        "lead_analysis": an["lead_analysis"],
        "lead_audio_preserved": an["lead_audio_preserved"],
        "lead_notes_transcribed": an["lead_notes_transcribed"],
        "solo_window_one_based": meta.get("solo_window_one_based"),
        "solo_notes": meta.get("solo_notes"),
        "chord_slots_total": len(markers),
        "chord_no_chord_N_slots": len(n_slots),
        "chord_no_chord_sample_bars": [f"{i//2+1}.{i%2+1} ({beats[2*i]:.1f}s)" for i in n_slots[:10]],
        "chord_single_slot_flips_count": len(flips),
        "chord_single_slot_flips_sample": flips[:8],
        "vocal_backing_balance": audio_info.get("vocal_backing_balance", {}),
        "audio_qc": qc,
        "cache_hit": an.get("cache_hit"),
    }

    # Optional ground-truth comparison for controlled MIDI round-trip
    if ground_truth_mid is not None:
        gt_mid = MidiFile(ground_truth_mid)
        gt_bpm = next((tempo2bpm(m.tempo) for m in gt_mid.merged_track if m.type == "set_tempo"), 120.0)
        gt_parts = read_parts(ground_truth_mid.read_bytes())
        gt_lkey = select_lead_key(gt_parts, gt_lead_track)
        gt_bars = (max(pos + dur for ns in gt_parts.values() for pos, _, dur in ns) + 15) // 16
        gt_chords = source_harmony(None, gt_parts, gt_lkey, gt_bars * 2, use_markers=False)
        gt_bar_dur = 4 * 60.0 / gt_bpm
        # Compare downbeat offset modulo bar duration and BPM error
        bar_phase_err = (float(an["first_downbeat_seconds"]) % gt_bar_dur)
        bar_phase_err = min(bar_phase_err, gt_bar_dur - bar_phase_err)
        # Compare chords aligned by actual time (seconds) against ground truth half-bars
        matched_slots, root_hits, mismatch_examples = 0, 0, []
        for slot, m_str in enumerate(markers):
            t_mid = float(0.5 * (beats[2 * slot] + beats[min(len(beats) - 1, 2 * slot + 2)]))
            gt_slot = int(t_mid / (2 * 60.0 / gt_bpm))
            if 0 <= gt_slot < len(gt_chords) and gt_chords[gt_slot] is not None:
                est = parse_chord(m_str)
                matched_slots += 1
                if est is not None and est.root == gt_chords[gt_slot].root:
                    root_hits += 1
                elif len(mismatch_examples) < 10:
                    mismatch_examples.append({
                        "audio_bar": slot // 2 + 1, "time_s": round(t_mid, 2),
                        "estimated": m_str, "gt_bar": gt_slot // 2 + 1, "gt_root_pc": gt_chords[gt_slot].root,
                    })
        diag["ground_truth_comparison"] = {
            "gt_bpm": round(float(gt_bpm), 2),
            "bpm_error": round(med_bpm - float(gt_bpm), 2),
            "gt_bars": gt_bars,
            "bar_count_diff": meta["bars"] - gt_bars,
            "downbeat_phase_error_s": round(bar_phase_err, 3),
            "gt_first_sounding_bar_s": round(gt_bar_dur, 3),  # Tubthumping bar 1 is silent, bar 2 starts at gt_bar_dur
            "time_aligned_chord_root_accuracy": round(root_hits / matched_slots, 3) if matched_slots else None,
            "time_aligned_chord_slots": matched_slots,
            "chord_mismatch_examples": mismatch_examples,
        }
    return diag


def render_source_midi_to_mp3(src_mid: Path, out_mp3: Path) -> Path:
    wav = out_mp3.with_suffix(".wav")
    cmd = [str(fmd.SYNTH), "-ni", "-g", "0.6", "-r", "44100", "-F", str(wav), str(fmd.FONT), str(src_mid)]
    subprocess.run(cmd, check=True, capture_output=True)
    fmd.wav_to_mp3(wav, out_mp3)
    return out_mp3


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    summary = {"clean_planner_sha256_expected": fmd.EXPECTED_CLEAN_SHA, "demos": {}}

    # (b) Real studio MP3 functional demo: Josh_Woodward_Knock.mp3
    real_out = OUT / "real_mp3_josh_woodward_knock"
    real_out.mkdir(parents=True, exist_ok=True)
    print("Running (b) real MP3 auto demo: Josh_Woodward_Knock.mp3 ...", flush=True)
    run_b1 = run_cover_sarki(REAL_MP3, real_out)
    checks_b1 = verify_clean_d_metadata(real_out / "cover.json")
    diag_b1 = diagnose_audio_analysis(real_out / "cover.json", real_out)
    print(f"  Done in {run_b1['duration_s']}s | bars={diag_b1['bars']} bpm={diag_b1['median_bpm']} "
          f"downbeat={diag_b1['first_downbeat_s']}s vocal_preserved={diag_b1['lead_audio_preserved']} "
          f"solo={diag_b1['solo_window_one_based']} peak={diag_b1['audio_qc']['peak_dbfs']}dBFS", flush=True)

    # Cache-hit verification on real MP3 (same input + same cache dir -> new out dir)
    real_cached = OUT / "real_mp3_cache_verify"
    real_cached.mkdir(parents=True, exist_ok=True)
    print("Verifying cache hit on Josh_Woodward_Knock.mp3 ...", flush=True)
    run_b2 = run_cover_sarki(REAL_MP3, real_cached, extra_args=("-MidiOnly",))
    meta_b2 = json.loads((real_cached / "cover.json").read_text(encoding="utf-8"))
    cache_hit_b2 = meta_b2["source_analysis"]["cache_hit"]
    assert cache_hit_b2 == {"stems": True, "analysis": True}, f"Expected cache hit, got {cache_hit_b2}"
    print(f"  Cache hit verified in {run_b2['duration_s']}s (vs {run_b1['duration_s']}s cold)!", flush=True)

    summary["demos"]["b_real_mp3_josh_woodward_knock"] = {
        "input_mp3": str(REAL_MP3),
        "input_sha256": fmd.sha256_file(REAL_MP3),
        "out_dir": str(real_out),
        "cover_wav": str(real_out / "cover.wav"),
        "cover_mp3": str(real_out / "cover.mp3"),
        "cover_mid": str(real_out / "cover.mid"),
        "run": run_b1,
        "cache_rerun_midi_only": {"duration_s": run_b2["duration_s"], "cache_hit": cache_hit_b2},
        "metadata_checks": checks_b1,
        "diagnostics": diag_b1,
    }

    # (a) Controlled MIDI-rendered MP3 round-trip: Tubthumping.mid -> source_tubthumping.mp3 -> automatic clean D
    rt_src_mp3 = OUT / "source_tubthumping_rendered.mp3"
    print("Rendering controlled round-trip source MP3 from Tubthumping.mid ...", flush=True)
    render_source_midi_to_mp3(TUB_MID, rt_src_mp3)

    rt_auto_out = OUT / "roundtrip_tubthumping_auto"
    rt_auto_out.mkdir(parents=True, exist_ok=True)
    print("Running (a) automatic MP3 round-trip on source_tubthumping_rendered.mp3 ...", flush=True)
    run_a_auto = run_cover_sarki(rt_src_mp3, rt_auto_out)
    checks_a_auto = verify_clean_d_metadata(rt_auto_out / "cover.json")
    diag_a_auto = diagnose_audio_analysis(rt_auto_out / "cover.json", rt_auto_out,
                                          ground_truth_mid=TUB_MID, gt_lead_track=6)
    print(f"  Auto round-trip done in {run_a_auto['duration_s']}s | bars={diag_a_auto['bars']} "
          f"bpm={diag_a_auto['median_bpm']} (gt={diag_a_auto['ground_truth_comparison']['gt_bpm']}) "
          f"chord_root_acc={diag_a_auto['ground_truth_comparison']['time_aligned_chord_root_accuracy']} "
          f"peak={diag_a_auto['audio_qc']['peak_dbfs']}dBFS", flush=True)

    # Also run a separate controlled beat-guide round-trip so automatic vs guided errors are separated cleanly!
    rt_guided_out = OUT / "roundtrip_tubthumping_beat_guided"
    rt_guided_out.mkdir(parents=True, exist_ok=True)
    print("Running separate beat-guided round-trip (reusing cached stems) ...", flush=True)
    run_a_guided = run_cover_sarki(rt_src_mp3, rt_guided_out, extra_args=("-BeatGuide", str(TUB_MID)))
    checks_a_guided = verify_clean_d_metadata(rt_guided_out / "cover.json")
    diag_a_guided = diagnose_audio_analysis(rt_guided_out / "cover.json", rt_guided_out,
                                            ground_truth_mid=TUB_MID, gt_lead_track=6)
    print(f"  Beat-guided round-trip done in {run_a_guided['duration_s']}s | bars={diag_a_guided['bars']} "
          f"bpm={diag_a_guided['median_bpm']} chord_root_acc={diag_a_guided['ground_truth_comparison']['time_aligned_chord_root_accuracy']} "
          f"cache_hit={diag_a_guided['cache_hit']}", flush=True)

    summary["demos"]["a_controlled_roundtrip_auto"] = {
        "source_midi": str(TUB_MID),
        "rendered_input_mp3": str(rt_src_mp3),
        "out_dir": str(rt_auto_out),
        "cover_wav": str(rt_auto_out / "cover.wav"),
        "cover_mp3": str(rt_auto_out / "cover.mp3"),
        "cover_mid": str(rt_auto_out / "cover.mid"),
        "run": run_a_auto,
        "metadata_checks": checks_a_auto,
        "diagnostics": diag_a_auto,
    }
    summary["demos"]["a_controlled_roundtrip_beat_guided"] = {
        "source_midi": str(TUB_MID),
        "rendered_input_mp3": str(rt_src_mp3),
        "beat_guide": str(TUB_MID),
        "out_dir": str(rt_guided_out),
        "cover_wav": str(rt_guided_out / "cover.wav"),
        "cover_mp3": str(rt_guided_out / "cover.mp3"),
        "cover_mid": str(rt_guided_out / "cover.mid"),
        "run": run_a_guided,
        "metadata_checks": checks_a_guided,
        "diagnostics": diag_a_guided,
    }

    (OUT / "mp3_demo_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", OUT / "mp3_demo_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
