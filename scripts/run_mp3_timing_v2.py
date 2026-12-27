"""Re-run Tubthumping (auto + beat-guide) and Knock (auto) under outputs/full_song_demo/mp3_timing_v2.

Reuses the existing Demucs stem cache (mp3_demo/_cache) while recomputing beat/transcription analysis
under timing_v2, compares before/after metrics, and renders an equal-loudness A/B clip around ~1:57 for Knock.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import render_listening_pack as rl
import run_full_midi_demo as fmd
import run_mp3_demos as m3

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V1_OUT = H / "outputs/full_song_demo/mp3_demo"
V2_OUT = H / "outputs/full_song_demo/mp3_timing_v2"
SHARED_CACHE = V1_OUT / "_cache"
RT_MP3 = V1_OUT / "source_tubthumping_rendered.mp3"


def run_ps1(input_path: Path, out_dir: Path, *, extra_args=()):
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File", str(m3.PS1),
        "-InputPath", str(input_path),
        "-Style", "metal",
        "-Out", str(out_dir),
        "-CleanD",
        "-AddSolo",
        "-CacheDir", str(SHARED_CACHE),
        *extra_args,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.time() - t0, 2)
    (out_dir / "ps1_run.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Cover-Sarki.ps1 failed ({proc.returncode}):\n{proc.stderr[-1500:]}\n{proc.stdout[-800:]}")
    return {"command": " ".join(cmd), "duration_s": dt, "stdout_tail": proc.stdout.strip().splitlines()[-5:]}


def build_knock_ab_1m57(v1_dir: Path, v2_dir: Path, out_wav: Path, out_mp3: Path) -> dict:
    # Align both WAVs to original MP3 time [112.0s, 126.0s] (1:52 to 2:06, centered on 1:57.36 = 117.36s!)
    m1 = json.loads((v1_dir / "cover.json").read_text(encoding="utf-8"))
    m2 = json.loads((v2_dir / "cover.json").read_text(encoding="utf-8"))
    db1 = float(m1["source_analysis"]["first_downbeat_seconds"])
    db2 = float(m2["source_analysis"]["first_downbeat_seconds"])
    song_t0, song_t1 = 112.0, 126.0
    sr = 44100
    x1, sr1 = sf.read(v1_dir / "cover.wav", dtype="float64", always_2d=True)
    x2, sr2 = sf.read(v2_dir / "cover.wav", dtype="float64", always_2d=True)
    assert sr1 == sr and sr2 == sr
    s1_a, s1_b = int(round((song_t0 - db1) * sr)), int(round((song_t1 - db1) * sr))
    s2_a, s2_b = int(round((song_t0 - db2) * sr)), int(round((song_t1 - db2) * sr))
    c1, c2 = x1[s1_a:s1_b], x2[s2_a:s2_b]
    n = min(len(c1), len(c2))
    c1, c2 = c1[:n], c2[:n]
    l1, l2 = rl.lufs(c1), rl.lufs(c2)
    pk1, pk2 = float(np.max(np.abs(c1))), float(np.max(np.abs(c2)))
    target = float(np.mean([l1, l2]))
    for lv, pk in ((l1, pk1), (l2, pk2)):
        if pk > 0:
            target = min(target, lv + 20 * np.log10(10 ** (-1 / 20) / pk))
    g1, g2 = target - l1, target - l2
    m_1, m_2 = c1 * 10 ** (g1 / 20), c2 * 10 ** (g2 / 20)
    fade = int(0.015 * sr)
    ramp = np.linspace(0.0, 1.0, fade)[:, None]
    for arr in (m_1, m_2):
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    gap = np.zeros((int(1.5 * sr), 2), dtype=np.float64)
    joined = np.concatenate([m_1, gap, m_2], axis=0)
    sf.write(out_wav, joined, sr, subtype="PCM_24")
    fmd.wav_to_mp3(out_wav, out_mp3)
    dur = n / sr
    return {
        "song_time_window_s": [song_t0, song_t1],
        "song_time_window_mmss": ["1:52.0", "2:06.0"],
        "glitch_center_song_s": 117.36,
        "wav_offsets_s": {"old_timing": [round(song_t0 - db1, 3), round(song_t1 - db1, 3)],
                          "v2_timing": [round(song_t0 - db2, 3), round(song_t1 - db2, 3)]},
        "order": ["old_timing", "v2_timing"],
        "timeline": [
            {"label": "old_timing", "start_s": 0.0, "end_s": round(dur, 3)},
            {"label": "v2_timing", "start_s": round(dur + 1.5, 3), "end_s": round(2 * dur + 1.5, 3)},
        ],
        "target_lufs": round(target, 2),
        "raw_lufs": {"old_timing": round(l1, 2), "v2_timing": round(l2, 2)},
        "gains_db": {"old_timing": round(g1, 3), "v2_timing": round(g2, 3)},
        "matched_lufs": {"old_timing": round(rl.lufs(m_1), 2), "v2_timing": round(rl.lufs(m_2), 2)},
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(joined))), 1e-9)), 2),
        "wav": str(out_wav),
        "mp3": str(out_mp3),
    }


def main() -> int:
    V2_OUT.mkdir(parents=True, exist_ok=True)
    v1_rep = json.loads((V1_OUT / "mp3_demo_report.json").read_text(encoding="utf-8"))["demos"]

    runs_spec = [
        ("b_real_mp3_josh_woodward_knock", "real_mp3_josh_woodward_knock", m3.REAL_MP3, (), None, None),
        ("a_controlled_roundtrip_auto", "roundtrip_tubthumping_auto", RT_MP3, (), m3.TUB_MID, 6),
        ("a_controlled_roundtrip_beat_guided", "roundtrip_tubthumping_beat_guided", RT_MP3, ("-BeatGuide", str(m3.TUB_MID)), m3.TUB_MID, 6),
    ]

    report = {"timing_version": "timing_v2", "shared_stem_cache": str(SHARED_CACHE), "comparisons": {}}
    for key, dirname, inp, extra, gt_mid, gt_ltrack in runs_spec:
        odir = V2_OUT / dirname
        odir.mkdir(parents=True, exist_ok=True)
        print(f"Running v2: {dirname} ...", flush=True)
        run_info = run_ps1(inp, odir, extra_args=extra)
        checks = m3.verify_clean_d_metadata(odir / "cover.json")
        diag = m3.diagnose_audio_analysis(odir / "cover.json", odir, ground_truth_mid=gt_mid, gt_lead_track=gt_ltrack)
        cmeta = json.loads((odir / "cover.json").read_text(encoding="utf-8"))
        tdiag = cmeta["source_analysis"].get("timing_diagnostics", {})
        v1_diag = v1_rep[key]["diagnostics"]

        # Count extreme half/double-time jumps (>30% deviation from median BPM)
        def extreme_jumps(cover_json_path):
            j = json.loads(Path(cover_json_path).read_text(encoding="utf-8"))
            b = np.asarray(j["source_analysis"]["beats_seconds"], dtype=float)
            ibis = np.diff(b)
            med = float(np.median(ibis))
            return int(np.sum((ibis < 0.72 * med) | (ibis > 1.30 * med)))

        v1_ext = extreme_jumps(Path(v1_rep[key]["out_dir"]) / "cover.json")
        v2_ext = extreme_jumps(odir / "cover.json")

        report["comparisons"][key] = {
            "v1_dir": v1_rep[key]["out_dir"],
            "v2_dir": str(odir),
            "v2_cover_wav": str(odir / "cover.wav"),
            "v2_cover_mp3": str(odir / "cover.mp3"),
            "v2_cover_mid": str(odir / "cover.mid"),
            "run": run_info,
            "metadata_checks": checks,
            "timing_diagnostics_v2": tdiag,
            "before_v1": {
                "bars": v1_diag["bars"],
                "first_downbeat_s": v1_diag["first_downbeat_s"],
                "median_bpm": v1_diag["median_bpm"],
                "bpm_p05_p95": v1_diag["bpm_p05_p95"],
                "tempo_outlier_bars_gt5pct": v1_diag["tempo_outlier_bars_gt5pct_count"],
                "extreme_half_double_beat_jumps": v1_ext,
                "ground_truth": v1_diag.get("ground_truth_comparison"),
                "peak_dbfs": v1_diag["audio_qc"]["peak_dbfs"],
                "duration_s": v1_diag["audio_qc"]["duration_s"],
            },
            "after_v2": {
                "bars": diag["bars"],
                "first_downbeat_s": diag["first_downbeat_s"],
                "median_bpm": diag["median_bpm"],
                "bpm_p05_p95": diag["bpm_p05_p95"],
                "tempo_outlier_bars_gt5pct": diag["tempo_outlier_bars_gt5pct_count"],
                "tempo_outlier_bars_sample": diag["tempo_outlier_bars_sample"],
                "extreme_half_double_beat_jumps": v2_ext,
                "ground_truth": diag.get("ground_truth_comparison"),
                "cache_hit": diag["cache_hit"],
                "vocal_backing_balance": diag["vocal_backing_balance"],
                "peak_dbfs": diag["audio_qc"]["peak_dbfs"],
                "clipped_samples": diag["audio_qc"]["clipped_samples"],
                "duration_s": diag["audio_qc"]["duration_s"],
            },
        }
        print(f"  {dirname}: bars {v1_diag['bars']}->{diag['bars']} | ext_jumps {v1_ext}->{v2_ext} | "
              f"outliers>5% {v1_diag['tempo_outlier_bars_gt5pct_count']}->{diag['tempo_outlier_bars_gt5pct_count']} | "
              f"repairs={len(tdiag.get('beat_repairs', []))} | cache={diag['cache_hit']} | dt={run_info['duration_s']}s",
              flush=True)

    # Verify v2 cache hit on Knock re-run (analysis should now hit cache!)
    knock_v2_cache = V2_OUT / "knock_cache_verify"
    knock_v2_cache.mkdir(parents=True, exist_ok=True)
    cache_run = run_ps1(m3.REAL_MP3, knock_v2_cache, extra_args=("-MidiOnly",))
    cache_meta = json.loads((knock_v2_cache / "cover.json").read_text(encoding="utf-8"))
    report["v2_cache_rerun_verify"] = {
        "duration_s": cache_run["duration_s"],
        "cache_hit": cache_meta["source_analysis"]["cache_hit"],
    }
    assert cache_meta["source_analysis"]["cache_hit"] == {"stems": True, "analysis": True}

    # Build Knock ~1:57 A/B equal-loudness comparison
    ab = build_knock_ab_1m57(
        V1_OUT / "real_mp3_josh_woodward_knock",
        V2_OUT / "real_mp3_josh_woodward_knock",
        V2_OUT / "compare_knock_1m57_old_vs_v2.wav",
        V2_OUT / "compare_knock_1m57_old_vs_v2.mp3",
    )
    report["knock_1m57_ab"] = ab
    (V2_OUT / "before_after_timing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Knock 1:57 A/B:", ab["timeline"], ab["gains_db"], ab["matched_lufs"])
    print("Wrote", V2_OUT / "before_after_timing_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
