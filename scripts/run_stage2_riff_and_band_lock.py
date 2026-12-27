"""Stage 2: Run Mode E (cohesive riff & band lock, legacy solo, identical soundfonts/mix) on Tubthumping (MIDI + MP3 bass_only) and Heart (MIDI), verify timelines, and produce the first Tubthumping old->new A/B immediately."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile

import diagnose_stage1_musicality as diag1
import render_listening_pack as rl
from songgen.cover.character import track_pitch_events
from songgen.cover.performance import midi_tick_seconds
from songgen.cover import source_aware as sa

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PS1 = H / "scripts" / "Cover-Sarki.ps1"
CACHE_DIR = H / "outputs" / "full_song_demo" / "mp3_demo" / "_cache"

OUT = H / "outputs" / "arrangement_musicality_v1" / "stage2_riff_lock"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
TUB_MP3 = H / "outputs/full_song_demo/mp3_demo/source_tubthumping_rendered.mp3"
HEART_MID = P / r"data\data\Heart\Straight_On.mid"

REF_TUB_MIDI_WAV = H / "outputs/full_song_demo/midi_demo/clean_D_full/cover.wav"
REF_TUB_MP3_WAV = H / "outputs/release_candidate_local/stage2_runs/tubthumping_auto_bass_only/cover.wav"
REF_HEART_MIDI_WAV = H / "outputs/release_candidate_local/full_midi_second_song/clean_D_full/cover.wav"


def wav_to_mp3(wav: Path, mp3: Path, bitrate: str = "192k") -> None:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)


def run_cover_ps1(input_path: Path, out_dir: Path, *, mode: str = "E", chord_mode: str = "bass_only",
                  solo_mode: str = "legacy", add_solo: bool = True, lead_track: int = -1) -> float:
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File", str(PS1),
        "-InputPath", str(input_path),
        "-Style", "metal",
        "-CleanD",
        "-ArrangementMode", mode,
        "-SoloMode", solo_mode,
        "-ChordMode", chord_mode,
        "-CacheDir", str(CACHE_DIR),
        "-Out", str(out_dir),
    ]
    if add_solo:
        cmd.append("-AddSolo")
    if lead_track >= 0:
        cmd += ["-LeadTrack", str(lead_track)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"PS1 failed ({out_dir}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    cj = json.loads((out_dir / "cover.json").read_text(encoding="utf-8"))
    assert cj["weights_loaded"]["band_planner"]["sha256"] == EXPECTED_CLEAN_SHA
    assert not cj.get("character_groove_loaded", False)
    assert not cj.get("arrangement_density_loaded", False)
    return dt


def make_ab_clip(wav_a: Path, wav_b: Path, label_a: str, label_b: str,
                 t0: float, t1: float, out_stem: Path, gap_s: float = 1.5) -> dict:
    xa, sra = sf.read(wav_a, dtype="float64", always_2d=True)
    xb, srb = sf.read(wav_b, dtype="float64", always_2d=True)
    assert sra == srb == 44100
    sr = sra
    s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
    ca, cb = xa[s0:s1], xb[s0:s1]
    n = min(len(ca), len(cb))
    ca, cb = ca[:n], cb[:n]
    la, lb = rl.lufs(ca), rl.lufs(cb)
    pka, pkb = float(np.max(np.abs(ca))), float(np.max(np.abs(cb)))
    target = float(np.mean([la, lb]))
    for l_val, pk in ((la, pka), (lb, pkb)):
        if pk > 0:
            target = min(target, l_val + 20 * np.log10(10 ** (-1.0 / 20.0) / pk))
    ga, gb = target - la, target - lb
    ma = ca * (10 ** (ga / 20.0))
    mb = cb * (10 ** (gb / 20.0))
    fade = int(0.015 * sr)
    ramp = np.linspace(0.0, 1.0, fade)[:, None]
    for arr in (ma, mb):
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    gap = np.zeros((int(round(gap_s * sr)), 2), dtype=np.float64)
    joined = np.concatenate([ma, gap, mb], axis=0)
    out_wav = out_stem.with_suffix(".wav")
    out_mp3 = out_stem.with_suffix(".mp3")
    sf.write(out_wav, joined, sr, subtype="PCM_24")
    wav_to_mp3(out_wav, out_mp3)
    dur = n / sr
    peak = float(np.max(np.abs(joined)))
    return {
        "window_s": [round(t0, 2), round(t1, 2)],
        "excerpt_s": round(dur, 2),
        "order": [label_a, label_b],
        "timeline": [
            {"label": label_a, "start_s": 0.0, "end_s": round(dur, 2)},
            {"label": "silence", "start_s": round(dur, 2), "end_s": round(dur + gap_s, 2)},
            {"label": label_b, "start_s": round(dur + gap_s, 2), "end_s": round(2 * dur + gap_s, 2)},
        ],
        "matched_lufs": {label_a: round(rl.lufs(ma), 2), label_b: round(rl.lufs(mb), 2)},
        "gains_db": {label_a: round(ga, 3), label_b: round(gb, 3)},
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": int(np.sum(np.abs(joined) >= 0.999)),
        "wav": str(out_wav),
        "mp3": str(out_mp3),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Tubthumping MP3 bass_only Mode E (no solo, exact counterpart to stage2_runs/tubthumping_auto_bass_only)
    tub_mp3_dir = OUT / "tubthumping_mp3_bass_only_modeE"
    print("[Stage2] Running Tubthumping MP3 bass_only Mode E ...")
    dt1 = run_cover_ps1(TUB_MP3, tub_mp3_dir, mode="E", chord_mode="bass_only", solo_mode="legacy", add_solo=False)
    print(f"  done in {dt1:.1f}s")

    # 2. Tubthumping full MIDI Mode E (legacy solo, exact counterpart to clean_D_full)
    tub_midi_dir = OUT / "tubthumping_midi_modeE"
    print("[Stage2] Running Tubthumping full MIDI Mode E ...")
    dt2 = run_cover_ps1(TUB_MID, tub_midi_dir, mode="E", solo_mode="legacy", add_solo=True, lead_track=6)
    print(f"  done in {dt2:.1f}s")

    # 3. IMMEDIATELY produce first Tubthumping old->new A/B clips before moving on!
    # (a) MP3 bass_only: Bars 35-44 (78.5 - 101.0s): quiet verse -> transition fill -> chorus riff + 2 riff returns!
    ab_tub_mp3 = make_ab_clip(
        REF_TUB_MP3_WAV, tub_mp3_dir / "cover.wav",
        "clean_D_bass_only", "mode_E_cohesive_riff_bass_only",
        78.5, 101.0,
        OUT / "stage2_ab_tubthumping_mp3_bars35_44_D_vs_E",
    )
    # (b) Full MIDI: Bars 5-16 (9.14 - 36.57s): intro lift -> Chorus 1 (two 4-bar riff phrases) -> quiet Verse 1 drop!
    tub_mid_obj = MidiFile(tub_midi_dir / "cover.mid")
    sec_map = midi_tick_seconds(tub_mid_obj)
    tpb = tub_mid_obj.ticks_per_beat
    t0_m = float(sec_map[4 * 4 * tpb])
    t1_m = float(sec_map[16 * 4 * tpb])
    ab_tub_midi = make_ab_clip(
        REF_TUB_MIDI_WAV, tub_midi_dir / "cover.wav",
        "clean_D_full", "mode_E_cohesive_riff",
        t0_m, t1_m,
        OUT / "stage2_ab_tubthumping_midi_bars5_16_D_vs_E",
    )
    print("[Stage2] First Tubthumping A/B clips ready:", ab_tub_mp3["mp3"], ab_tub_midi["mp3"])

    # 4. Apply exact same Mode E to Heart - Straight On (full MIDI, legacy solo)
    heart_midi_dir = OUT / "heart_midi_modeE"
    print("[Stage2] Running Heart - Straight On full MIDI Mode E ...")
    dt3 = run_cover_ps1(HEART_MID, heart_midi_dir, mode="E", solo_mode="legacy", add_solo=True, lead_track=5)
    print(f"  done in {dt3:.1f}s")

    # 5. Diagnose timelines of all three new Mode E outputs
    diag = {
        "tubthumping_mp3_modeE": diag1.analyze_song(
            "Tubthumping_MP3_bass_only_modeE",
            tub_mp3_dir / "cover.mid",
            [("lift_and_chorus_bars5_13", 5, 13), ("verse_bars14_21", 14, 21), ("prechorus_chorus_bars35_44", 35, 44)],
        ),
        "tubthumping_midi_modeE": diag1.analyze_song(
            "Tubthumping_MIDI_modeE",
            tub_midi_dir / "cover.mid",
            [("lift_and_chorus_bars5_13", 5, 13), ("verse_bars14_21", 14, 21), ("quiet_and_break_bars34_41", 34, 41)],
        ),
        "heart_midi_modeE": diag1.analyze_song(
            "Heart_MIDI_modeE",
            heart_midi_dir / "cover.mid",
            [("pre_solo_bars67_70", 67, 70), ("solo_bars71_74", 71, 74), ("post_solo_band_entry_bars75_82", 75, 82), ("verse_chorus_sample_bars15_24", 15, 24)],
        ),
        "ab_clips": {
            "tubthumping_mp3_bars35_44": ab_tub_mp3,
            "tubthumping_midi_bars5_16": ab_tub_midi,
        },
    }
    out_json = OUT / "stage2_modeE_report.json"
    out_json.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")

    for k in ("tubthumping_mp3_modeE", "tubthumping_midi_modeE", "heart_midi_modeE"):
        d = diag[k]
        print(f"=== {k} ===")
        print(f"  unique_guitar_masks={d['unique_guitar_bar_rhythms_across_active_bars']} adj_jacc={d['mean_adjacent_bar_guitar_rhythm_jaccard']} gb_jacc={d['mean_guitar_bass_step_jaccard']} bass_kick={d['mean_bass_on_kick_ratio']}")
        print(f"  guitar_dur_hist={d['guitar_dur_16th_histogram']} bass_dur_hist={d['bass_dur_16th_histogram']}")
        print(f"  crashes({len(d['crash_bars'])})={d['crash_bars']} fills({len(d['fill_bars'])})={d['fill_bars']}")
        for sname, sec in d["sections"].items():
            print(f"  -- {sname} (G masks={sec['distinct_guitar_rhythm_masks_in_window']}, H masks={sec['distinct_hat_masks_in_window']}) --")
            for r in sec["timeline"]:
                print(f"    Bar {r['bar']:3d}: G={r['guitar_grid']} d={r['guitar_durs_16th']} | B={r['bass_grid']} | K={r['kick_grid']} | S={r['snare_grid']} | H={r['hat_grid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
