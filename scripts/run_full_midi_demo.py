"""Generate and verify the full-song MIDI metal cover demo (Chumbawamba - Tubthumping) + two comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from mido import MidiFile, tempo2bpm

import render_listening_pack as rl
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import track_pitch_events
from songgen.cover.performance import midi_tick_seconds, render_mix
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
PKG = P / "screened_eval_handoff" / "screened_eval_handoff"
AUDIT_DEPS = P / "DL-project-upstream" / "outputs" / "audit_deps"

CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"
OLD_CKPT = H / "models/symbolic-cover/band_planner.pt"

SYNTH = M / r"listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
FONT = AUDIT_DEPS / r"pretty_midi\TimGM6mb.sf2"
DIST_BANK = M / r"audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2"
CLEAN_BANK = M / r"audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2"
DRUM_BANK = M / r"audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2"

OUT = H / "outputs/full_song_demo/midi_demo"
STYLE = "metal"
COMP_ID = "starock:Chumbawamba/Tubthumping.mid"
LEAD_TRACK = 6


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav_to_mp3(wav: Path, mp3: Path, bitrate: str = "192k") -> None:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)


def verify_lead_and_tempo_vs_source(gen_path: Path, src_mid: MidiFile, lead_key, total_bars: int) -> dict:
    gen = MidiFile(gen_path)
    src_ticks = src_mid.ticks_per_beat
    limit = total_bars * 4 * src_ticks

    src_lead = sorted(
        (s_on, min(s_off, limit), pitch, vel)
        for s_on, s_off, pitch, vel in track_pitch_events(src_mid, lead_key)
        if 0 <= s_on < limit and s_off > s_on
    )
    gen_lead_idx = next(i for i, t in enumerate(gen.tracks) if t.name == "lead")
    gen_lead = sorted(track_pitch_events(gen, (gen_lead_idx, sa.ALL_CHANNELS["lead"], lead_key[2], "lead")))

    def tempo_events(mid: MidiFile):
        out = []
        tick = 0
        for msg in mid.merged_track:
            tick += msg.time
            if msg.type == "set_tempo" and tick < limit:
                out.append((tick, msg.tempo))
        return out

    src_tempos = tempo_events(src_mid)
    gen_tempos = tempo_events(gen)

    # Check bar count & end tick
    max_tick = max(sum(m.time for m in tr) for tr in gen.tracks)
    gen_bars = round(max_tick / (4 * gen.ticks_per_beat))

    # Check silent Bar 1 and trailing Bar 95 on accompaniment tracks
    bar1_accomp = 0
    bar_last_accomp = 0
    for tr in gen.tracks[1:]:
        if tr.name == "lead":
            continue
        t = 0
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity:
                if t < 4 * gen.ticks_per_beat:
                    bar1_accomp += 1
                if t >= (total_bars - 1) * 4 * gen.ticks_per_beat:
                    bar_last_accomp += 1

    return {
        "ticks_per_beat_match": gen.ticks_per_beat == src_ticks,
        "bars_expected": total_bars,
        "bars_generated": gen_bars,
        "lead_note_count_source": len(src_lead),
        "lead_note_count_generated": len(gen_lead),
        "lead_exact_match_notes_dur_vel": src_lead == gen_lead,
        "lead_unique_velocities": len({x[3] for x in gen_lead}),
        "tempo_events_source": src_tempos,
        "tempo_events_generated": gen_tempos,
        "tempo_map_exact_match": src_tempos == gen_tempos,
        "bar1_accomp_note_ons": bar1_accomp,
        "last_bar_accomp_note_ons": bar_last_accomp,
    }


def section_contrast_check(mid_path: Path) -> dict:
    mid = MidiFile(mid_path)
    tpb = mid.ticks_per_beat
    counts = {r: np.zeros(95, dtype=int) for r in ("rhythm", "bass", "drums", "guitar_feature")}
    vels = {r: [[] for _ in range(95)] for r in ("rhythm", "bass", "drums")}
    for tr in mid.tracks[1:]:
        if tr.name not in counts:
            continue
        t = 0
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity:
                b = int(t // (4 * tpb))
                if 0 <= b < 95:
                    counts[tr.name][b] += 1
                    if tr.name in vels:
                        vels[tr.name][b].append(m.velocity)
    # Verified Chumbawamba Tubthumping sections (0-based):
    # Intro: 1..4 (bars 2..5), Chorus 1+2+3: 5..12, 25..32, 45..52, Verse 1a+2a: 13..16, 33..36
    verse_bars = list(range(13, 17)) + list(range(33, 37))
    chorus_bars = list(range(5, 13)) + list(range(25, 33)) + list(range(45, 53))
    mean_v = lambda r, bs: round(float(np.mean([v for b in bs for v in vels[r][b]])), 2) if any(vels[r][b] for b in bs) else None
    return {
        "verse_mean_notes": {r: round(float(np.mean(counts[r][verse_bars])), 2) for r in ("rhythm", "bass", "drums")},
        "chorus_mean_notes": {r: round(float(np.mean(counts[r][chorus_bars])), 2) for r in ("rhythm", "bass", "drums")},
        "verse_mean_vel": {r: mean_v(r, verse_bars) for r in ("rhythm", "bass", "drums")},
        "chorus_mean_vel": {r: mean_v(r, chorus_bars) for r in ("rhythm", "bass", "drums")},
        "solo_bars_active": [int(b + 1) for b in range(95) if counts["guitar_feature"][b] > 0],
        "solo_total_notes": int(counts["guitar_feature"].sum()),
    }


def audio_qc(wav_path: Path) -> dict:
    x, sr = sf.read(wav_path, dtype="float64", always_2d=True)
    peak = float(np.max(np.abs(x)))
    clipped = int(np.sum(np.abs(x) >= 0.999))
    hop = sr  # 1-second RMS windows
    n_win = len(x) // hop
    rms_db = [20 * np.log10(max(float(np.sqrt(np.mean(x[i*hop:(i+1)*hop]**2))), 1e-7)) for i in range(n_win)]
    active_db = [v for v in rms_db if v > -50]
    max_step = max((abs(b - a) for a, b in zip(active_db, active_db[1:])), default=0.0)
    return {
        "duration_s": round(len(x) / sr, 2),
        "sample_rate": sr,
        "peak": round(peak, 4),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
        "integrated_lufs": round(rl.lufs(x), 2),
        "active_1s_rms_p10_p90_db": [round(float(np.percentile(active_db, 10)), 2),
                                     round(float(np.percentile(active_db, 90)), 2)] if active_db else None,
        "max_adjacent_1s_rms_jump_db": round(float(max_step), 2),
    }


def build_matched_comparison(wav_a: Path, wav_b: Path, label_a: str, label_b: str,
                             bar_start_1: int, bar_end_1_incl: int, seconds_map: np.ndarray,
                             tpb: int, out_wav: Path, out_mp3: Path) -> dict:
    t0 = float(seconds_map[(bar_start_1 - 1) * 4 * tpb])
    t1 = float(seconds_map[min(len(seconds_map) - 1, bar_end_1_incl * 4 * tpb)])
    sr = 44100
    s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
    xa, sra = sf.read(wav_a, dtype="float64", always_2d=True)
    xb, srb = sf.read(wav_b, dtype="float64", always_2d=True)
    assert sra == sr and srb == sr
    ca = xa[s0:s1]
    cb = xb[s0:s1]
    n = min(len(ca), len(cb))
    ca, cb = ca[:n], cb[:n]
    la, lb = rl.lufs(ca), rl.lufs(cb)
    pka, pkb = float(np.max(np.abs(ca))), float(np.max(np.abs(cb)))
    target = float(np.mean([la, lb]))
    for l_val, pk in ((la, pka), (lb, pkb)):
        if pk > 0:
            target = min(target, l_val + 20 * np.log10(10 ** (-1 / 20) / pk))
    ga, gb = target - la, target - lb
    ma = ca * 10 ** (ga / 20)
    mb = cb * 10 ** (gb / 20)
    # Gentle 15 ms fade in/out on excerpt edges to avoid click at cut boundaries
    fade = int(0.015 * sr)
    ramp = np.linspace(0.0, 1.0, fade)[:, None]
    for arr in (ma, mb):
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    gap = np.zeros((int(1.5 * sr), 2), dtype=np.float64)
    joined = np.concatenate([ma, gap, mb], axis=0)
    sf.write(out_wav, joined, sr, subtype="PCM_24")
    wav_to_mp3(out_wav, out_mp3)
    clip_dur = n / sr
    return {
        "bars_one_based_inclusive": [bar_start_1, bar_end_1_incl],
        "source_window_seconds": [round(t0, 3), round(t1, 3)],
        "order": [label_a, label_b],
        "timeline": [
            {"label": label_a, "start_s": 0.0, "end_s": round(clip_dur, 3)},
            {"label": label_b, "start_s": round(clip_dur + 1.5, 3), "end_s": round(2 * clip_dur + 1.5, 3)},
        ],
        "target_lufs": round(target, 2),
        "gains_db": {label_a: round(ga, 3), label_b: round(gb, 3)},
        "raw_lufs": {label_a: round(la, 2), label_b: round(lb, 2)},
        "matched_lufs": {label_a: round(rl.lufs(ma), 2), label_b: round(rl.lufs(mb), 2)},
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(joined))), 1e-9)), 2),
        "wav": str(out_wav),
        "mp3": str(out_mp3),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean checkpoint SHA mismatch: {clean_sha}"
    old_sha = sha256_file(OLD_CKPT)

    # Verify source is motif_dev and matches manifest SHA-256
    splits = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet").set_index("composition_id")
    songs = pd.read_parquet(PKG / "data/unified-v1.songs.parquet").set_index("composition_id")
    row, song = splits.loc[COMP_ID], songs.loc[COMP_ID]
    assert row["split"] == "motif_dev", f"Expected motif_dev, got {row['split']}"
    src_path = P / "data" / str(song["local_path"]).replace("\\", "/")
    assert sha256_file(src_path) == song["sha256"], "Source MIDI SHA-256 mismatch"

    raw = src_path.read_bytes()
    parts = read_parts(raw)
    lead_key = band_cover.select_lead_key(parts, LEAD_TRACK)
    lead_notes = monophonic(parts[lead_key])
    total_bars = ceil(max(pos + dur for notes in parts.values() for pos, _, dur in notes) / 16)
    src_mid = MidiFile(src_path)
    tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 105)

    old_model = band_cover.load_planner(OLD_CKPT)
    clean_model = band_cover.load_planner(CLEAN_CKPT)

    banks = {"guitar": DIST_BANK, "clean": CLEAN_BANK, "drums": DRUM_BANK}
    runs = [
        ("old_D_base", old_model, False, False),
        ("clean_D_base", clean_model, False, False),
        ("clean_D_full", clean_model, True, True),
    ]
    report = {
        "source": {
            "artist": str(song["artist"]),
            "title": str(song["title"]),
            "composition_id": COMP_ID,
            "group_key_v2": str(row["group_key_v2"]),
            "split": str(row["split"]),
            "path": str(src_path),
            "sha256": str(song["sha256"]),
            "lead_track": list(lead_key),
            "total_bars": total_bars,
        },
        "checkpoints": {
            "clean_planner": str(CLEAN_CKPT),
            "clean_planner_sha256": clean_sha,
            "old_planner": str(OLD_CKPT),
            "old_planner_sha256": old_sha,
            "character_groove_loaded": False,
            "arrangement_density_loaded": False,
            "other_neural_weights_loaded": [],
        },
        "soundfonts": {k: str(v) for k, v in {"general": FONT, **banks}.items()},
        "style": STYLE,
        "runs": {},
    }

    for name, model, full_song, add_solo in runs:
        rdir = OUT / name
        rdir.mkdir(parents=True, exist_ok=True)
        mid_path = rdir / f"{name}.mid"
        meta = band_cover.write_source_aware_cover(
            mid_path, model, src_mid, parts, lead_key, lead_notes, total_bars, tempo, STYLE,
            mode="D", start_bar=1, use_markers=False, full_song=full_song,
            add_solo=add_solo, preserve_source_lead=True,
        )
        ver = verify_lead_and_tempo_vs_source(mid_path, src_mid, lead_key, total_bars)
        contrast = section_contrast_check(mid_path)
        assert ver["lead_exact_match_notes_dur_vel"], f"{name}: lead mismatch!"
        assert ver["tempo_map_exact_match"], f"{name}: tempo mismatch!"
        assert ver["bars_generated"] == total_bars, f"{name}: bar count mismatch!"

        render_meta = render_mix(mid_path, rdir, SYNTH, FONT, style=STYLE, banks=banks)
        wav_path = rdir / "cover.wav"
        mp3_path = rdir / f"{name}.mp3"
        wav_to_mp3(wav_path, mp3_path)
        qc = audio_qc(wav_path)
        report["runs"][name] = {
            "midi": str(mid_path),
            "wav": str(wav_path),
            "mp3": str(mp3_path),
            "cover_meta": {k: v for k, v in meta.items() if k not in ("chords", "source_bar_activity", "tiers")},
            "verification": ver,
            "section_contrast": contrast,
            "render_meta": render_meta,
            "audio_qc": qc,
        }
        print(f"OK {name}: bars={ver['bars_generated']} lead_ok={ver['lead_exact_match_notes_dur_vel']} "
              f"tempo_ok={ver['tempo_map_exact_match']} bar1_acc={ver['bar1_accomp_note_ons']} "
              f"solo={contrast['solo_bars_active']} ({contrast['solo_total_notes']} notes) "
              f"peak={qc['peak_dbfs']}dBFS lufs={qc['integrated_lufs']}", flush=True)

    # Also copy primary final outputs to top-level midi_demo for convenience
    sec_map = midi_tick_seconds(MidiFile(OUT / "clean_D_full/clean_D_full.mid"))
    tpb = MidiFile(OUT / "clean_D_full/clean_D_full.mid").ticks_per_beat

    # Comparison (a): old_D_base vs clean_D_base (Bars 5-16: intro lift -> Chorus 1 -> Verse 1a drop)
    comp_a = build_matched_comparison(
        OUT / "old_D_base/cover.wav", OUT / "clean_D_base/cover.wav",
        "old_D", "clean_D", 5, 16, sec_map, tpb,
        OUT / "compare_a_oldD_vs_cleanD_bars5_16.wav",
        OUT / "compare_a_oldD_vs_cleanD_bars5_16.mp3",
    )
    # Comparison (b): clean_D_base vs clean_D_full (Bars 52-63: Chorus 3 exit -> Bridge/Solo Bars 55-58 -> Final Chorus lift)
    comp_b = build_matched_comparison(
        OUT / "clean_D_base/cover.wav", OUT / "clean_D_full/cover.wav",
        "clean_D_base", "clean_D_full_improved", 52, 63, sec_map, tpb,
        OUT / "compare_b_cleanD_base_vs_improved_bars52_63.wav",
        OUT / "compare_b_cleanD_base_vs_improved_bars52_63.mp3",
    )
    report["comparisons"] = {
        "a_oldD_vs_cleanD": comp_a,
        "b_cleanD_base_vs_improved": comp_b,
    }
    (OUT / "midi_demo_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Comparison A:", comp_a["timeline"], comp_a["gains_db"], comp_a["matched_lufs"])
    print("Comparison B:", comp_b["timeline"], comp_b["gains_db"], comp_b["matched_lufs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
