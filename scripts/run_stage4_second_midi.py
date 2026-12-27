"""Stage 4: Generate and verify a second full-song clean D MIDI cover (Heart - Straight On, 134 bars)."""

from __future__ import annotations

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
from songgen.cover.performance import render_mix
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
PKG = P / "screened_eval_handoff" / "screened_eval_handoff"
AUDIT_DEPS = P / "DL-project-upstream" / "outputs" / "audit_deps"

CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

SYNTH = M / r"listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
FONT = AUDIT_DEPS / r"pretty_midi\TimGM6mb.sf2"
DIST_BANK = M / r"audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2"
CLEAN_BANK = M / r"audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2"
DRUM_BANK = M / r"audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2"

OUT = H / "outputs/release_candidate_local/full_midi_second_song"
STYLE = "metal"
COMP_ID = "starock:Heart/Straight_On.mid"
LEAD_TRACK = 5


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav_to_mp3(wav: Path, mp3: Path, bitrate: str = "192k") -> None:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)


def verify_midi_vs_source(gen_path: Path, src_mid: MidiFile, lead_key, total_bars: int) -> dict:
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
    max_tick = max(sum(m.time for m in tr) for tr in gen.tracks)
    gen_bars = round(max_tick / (4 * gen.ticks_per_beat))

    # Count per-bar accompaniment notes & check solo overlap with lead
    counts = {r: np.zeros(total_bars, dtype=int) for r in ("lead", "rhythm", "bass", "drums", "guitar_feature")}
    vels = {r: [[] for _ in range(total_bars)] for r in ("rhythm", "bass", "drums")}
    for tr in gen.tracks[1:]:
        if tr.name not in counts:
            continue
        t = 0
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity:
                b = int(t // (4 * gen.ticks_per_beat))
                if 0 <= b < total_bars:
                    counts[tr.name][b] += 1
                    if tr.name in vels:
                        vels[tr.name][b].append(m.velocity)

    solo_bars = [int(b + 1) for b in range(total_bars) if counts["guitar_feature"][b] > 0]
    solo_lead_overlap_bars = [b for b in solo_bars if counts["lead"][b - 1] > 0]
    silent_lead_bars = [int(b + 1) for b in range(total_bars) if counts["lead"][b] == 0]

    # Contrast between low-activity vs high-activity active bars
    src_act = counts["rhythm"] + counts["bass"] + counts["drums"]
    active_idx = [b for b in range(total_bars) if src_act[b] > 0]
    q25, q75 = np.quantile(src_act[active_idx], (0.25, 0.75)) if active_idx else (0, 0)
    low_bars = [b for b in active_idx if src_act[b] <= q25]
    high_bars = [b for b in active_idx if src_act[b] >= q75]
    mean_v = lambda r, bs: round(float(np.mean([v for b in bs for v in vels[r][b]])), 2) if any(vels[r][b] for b in bs) else None

    return {
        "ticks_per_beat_match": gen.ticks_per_beat == src_ticks,
        "bars_expected": total_bars,
        "bars_generated": gen_bars,
        "lead_note_count_source": len(src_lead),
        "lead_note_count_generated": len(gen_lead),
        "lead_exact_match_notes_dur_vel": src_lead == gen_lead,
        "tempo_events_source": src_tempos,
        "tempo_events_generated": gen_tempos,
        "tempo_map_exact_match": src_tempos == gen_tempos,
        "solo_bars_active": solo_bars,
        "solo_total_notes": int(counts["guitar_feature"].sum()),
        "solo_lead_overlap_bars": solo_lead_overlap_bars,
        "silent_lead_bar_count": len(silent_lead_bars),
        "low_quartile_mean_notes": {r: round(float(np.mean(counts[r][low_bars])), 2) for r in ("rhythm", "bass", "drums")},
        "high_quartile_mean_notes": {r: round(float(np.mean(counts[r][high_bars])), 2) for r in ("rhythm", "bass", "drums")},
        "low_quartile_mean_vel": {r: mean_v(r, low_bars) for r in ("rhythm", "bass", "drums")},
        "high_quartile_mean_vel": {r: mean_v(r, high_bars) for r in ("rhythm", "bass", "drums")},
    }


def audio_qc(wav_path: Path, mp3_path: Path) -> dict:
    x, sr = sf.read(wav_path, dtype="float64", always_2d=True)
    peak = float(np.max(np.abs(x)))
    clipped = int(np.sum(np.abs(x) >= 0.999))
    hop = sr
    n_win = len(x) // hop
    rms_db = [20 * np.log10(max(float(np.sqrt(np.mean(x[i * hop : (i + 1) * hop] ** 2))), 1e-7)) for i in range(n_win)]
    active_db = [v for v in rms_db if v > -50]
    max_step = max((abs(b - a) for a, b in zip(active_db, active_db[1:])), default=0.0)
    info = sf.info(mp3_path)
    return {
        "playable_wav": len(x) > 0,
        "playable_mp3": info.frames > 0,
        "duration_s": round(len(x) / sr, 2),
        "mp3_duration_s": round(info.duration, 2),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
        "integrated_lufs": round(rl.lufs(x), 2),
        "max_adjacent_1s_rms_jump_db": round(float(max_step), 2),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean checkpoint SHA mismatch: {clean_sha}"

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
    tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 115)

    clean_model = band_cover.load_planner(CLEAN_CKPT)
    banks = {"guitar": DIST_BANK, "clean": CLEAN_BANK, "drums": DRUM_BANK}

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
            "tempo_bpm": tempo,
        },
        "checkpoints": {
            "clean_planner": str(CLEAN_CKPT),
            "clean_planner_sha256": clean_sha,
            "character_groove_loaded": False,
            "arrangement_density_loaded": False,
            "legacy_models_loaded": [],
        },
        "style": STYLE,
        "runs": {},
    }

    for name, full_song, add_solo in [
        ("clean_D_base", False, False),
        ("clean_D_full", True, True),
    ]:
        rdir = OUT / name
        rdir.mkdir(parents=True, exist_ok=True)
        mid_path = rdir / f"{name}.mid"
        meta = band_cover.write_source_aware_cover(
            mid_path, clean_model, src_mid, parts, lead_key, lead_notes, total_bars, tempo, STYLE,
            mode="D", start_bar=1, use_markers=False, full_song=full_song,
            add_solo=add_solo, preserve_source_lead=True,
        )
        ver = verify_midi_vs_source(mid_path, src_mid, lead_key, total_bars)
        assert ver["lead_exact_match_notes_dur_vel"], f"{name}: lead mismatch!"
        assert ver["tempo_map_exact_match"], f"{name}: tempo mismatch!"
        assert ver["bars_generated"] == total_bars, f"{name}: bar count mismatch!"
        assert not ver["solo_lead_overlap_bars"], f"{name}: solo overlapped lead!"

        render_meta = render_mix(mid_path, rdir, SYNTH, FONT, style=STYLE, banks=banks)
        wav_path = rdir / "cover.wav"
        mp3_path = rdir / f"{name}.mp3"
        wav_to_mp3(wav_path, mp3_path)
        qc = audio_qc(wav_path, mp3_path)
        report["runs"][name] = {
            "midi": str(mid_path),
            "wav": str(wav_path),
            "mp3": str(mp3_path),
            "cover_meta": {k: v for k, v in meta.items() if k not in ("chords", "source_bar_activity", "tiers")},
            "verification": ver,
            "render_meta": render_meta,
            "audio_qc": qc,
        }
        print(
            f"OK {name}: bars={ver['bars_generated']} lead_ok={ver['lead_exact_match_notes_dur_vel']} "
            f"tempo_ok={ver['tempo_map_exact_match']} solo={ver['solo_bars_active']} ({ver['solo_total_notes']} notes) "
            f"peak={qc['peak_dbfs']}dBFS lufs={qc['integrated_lufs']}",
            flush=True,
        )

    out_json = OUT / "heart_full_midi_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
