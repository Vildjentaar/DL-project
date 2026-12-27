"""Stage 4: Build at most 3 short equal-loudness A/B listening clips with exact timestamps and LUFS logs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import MidiFile

import render_listening_pack as rl
from songgen.cover.performance import midi_tick_seconds

H = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
RC = H / "outputs" / "release_candidate_local"
AB_DIR = RC / "ab_listening"
V2 = H / "outputs" / "full_song_demo" / "mp3_timing_v2"


def wav_to_mp3(wav: Path, mp3: Path, bitrate: str = "192k") -> None:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)


def make_ab_clip(
    wav_a: Path,
    wav_b: Path,
    label_a: str,
    label_b: str,
    t0: float,
    t1: float,
    out_stem: Path,
    *,
    why: str,
    what_changed: str,
    source_label: str,
    gap_s: float = 1.5,
) -> dict:
    xa, sra = sf.read(wav_a, dtype="float64", always_2d=True)
    xb, srb = sf.read(wav_b, dtype="float64", always_2d=True)
    assert sra == srb == 44100, f"Sample rate mismatch: {sra} vs {srb}"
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

    clip_dur = n / sr
    peak = float(np.max(np.abs(joined)))
    return {
        "source": source_label,
        "why_selected": why,
        "variable_tested": what_changed,
        "source_window_seconds": [round(t0, 2), round(t1, 2)],
        "excerpt_duration_s": round(clip_dur, 2),
        "order": [label_a, label_b],
        "timeline": [
            {"label": label_a, "start_s": 0.0, "end_s": round(clip_dur, 2)},
            {"label": "silence", "start_s": round(clip_dur, 2), "end_s": round(clip_dur + gap_s, 2)},
            {"label": label_b, "start_s": round(clip_dur + gap_s, 2), "end_s": round(2 * clip_dur + gap_s, 2)},
        ],
        "target_lufs": round(target, 2),
        "raw_lufs": {label_a: round(la, 2), label_b: round(lb, 2)},
        "gains_db": {label_a: round(ga, 3), label_b: round(gb, 3)},
        "matched_lufs": {label_a: round(rl.lufs(ma), 2), label_b: round(rl.lufs(mb), 2)},
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": int(np.sum(np.abs(joined) >= 0.999)),
        "wav": str(out_wav),
        "mp3": str(out_mp3),
        "inputs": {label_a: str(wav_a), label_b: str(wav_b)},
    }


def main() -> int:
    AB_DIR.mkdir(parents=True, exist_ok=True)
    clips = {}

    # A/B 1: Most informative MP3 chord candidate difference (Tubthumping auto, Bars 35-42, 78.5-96.5s)
    clips["ab1_tubthumping_mp3_chord_candidate"] = make_ab_clip(
        V2 / "roundtrip_tubthumping_auto" / "cover.wav",
        RC / "stage2_runs" / "tubthumping_auto_bass_only" / "cover.wav",
        "legacy",
        "bass_only",
        78.5,
        96.5,
        AB_DIR / "ab1_tubthumping_mp3_legacy_vs_bass_only",
        source_label="Chumbawamba - Tubthumping (controlled MIDI->MP3 round-trip, auto timing_v2)",
        why="Olcu 35-42 (78.5-96.5 s): 16 yari-olcunun 11'inde legacy E:sus4/D:sus4/E:m7 hatasi yaparken bass_only gercek A:M, G:M, F#:m7, B:m7 gecislerini geri kazaniyor (kök isabeti tum sarkida 0.694 -> 0.936).",
        what_changed="Yalnizca MP3 akor tahmini (legacy -> bass_only). Temiz planner, D aranjmani, timing_v2, lead ve render/miks ayni.",
    )

    # A/B 2: Second song (real MP3 Warriors) showing both generalization and where bass_only struggles (Bars 15-22, 46.0-68.0s)
    clips["ab2_warriors_real_mp3_chord_candidate"] = make_ab_clip(
        RC / "stage3_validation" / "warriors_auto_legacy" / "cover.wav",
        RC / "stage3_validation" / "warriors_auto_bass_only" / "cover.wav",
        "legacy",
        "bass_only",
        46.0,
        68.0,
        AB_DIR / "ab2_warriors_real_mp3_legacy_vs_bass_only",
        source_label="Imagine Dragons - Warriors (gercek MP3, auto timing_v2, 73.3 BPM yarim-zaman izgara)",
        why="Olcu 15-21 (46.0-68.0 s): gercek MP3'te bass_only bir yandan N/sabit F:5 bolmelerini C:M ve C#:M'ye acarken diger yandan bazi sub-bas/synth gecislerinde G:7 veya C:sus4 uretiyor; varsayilan karari icin en durust gercek MP3 sinavi.",
        what_changed="Yalnizca MP3 akor tahmini (legacy -> bass_only). Ayni gercek vokal stem'i, timing_v2, temiz planner, D aranjmani ve render/miks.",
    )

    # A/B 3: Second full-song MIDI cover solo + transition generalization (Heart - Straight On, Bars 69-78)
    heart_mid = MidiFile(RC / "full_midi_second_song" / "clean_D_full" / "clean_D_full.mid")
    sec_map = midi_tick_seconds(heart_mid)
    tpb = heart_mid.ticks_per_beat
    t0_h = float(sec_map[(69 - 1) * 4 * tpb])
    t1_h = float(sec_map[min(len(sec_map) - 1, 78 * 4 * tpb)])
    clips["ab3_heart_full_midi_solo_and_contrast"] = make_ab_clip(
        RC / "full_midi_second_song" / "clean_D_base" / "cover.wav",
        RC / "full_midi_second_song" / "clean_D_full" / "cover.wav",
        "clean_D_base",
        "clean_D_full_with_solo",
        t0_h,
        t1_h,
        AB_DIR / "ab3_heart_full_midi_base_vs_full_solo_bars69_78",
        source_label="Heart - Straight On (tam MIDI metal cover, 134 olcu, 115 BPM, motif_dev)",
        why="Olcu 69-78 (dogal enstrumantal bosluk 70-79): tam sarki D kontrastinin ve 71-74. olculere eklenen 19 notalik lead gitar solosunun Tubthumping disinda ikinci bir sarkida muzikal olarak genellenip genellenmedigini test eder.",
        what_changed="Yalnizca --full-song + --add-solo (clean_D_base -> clean_D_full). Ayni temiz planner, ayni kaynak lead (376 nota) ve tempo haritasi, ayni ses bankalari.",
    )

    manifest_path = AB_DIR / "ab_manifest.json"
    manifest_path.write_text(json.dumps(clips, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for k, v in clips.items():
        print(f"OK {k}: {v['order']} | {v['timeline'][0]['start_s']}-{v['timeline'][0]['end_s']}s / {v['timeline'][2]['start_s']}-{v['timeline'][2]['end_s']}s | LUFS={v['matched_lufs']} | peak={v['peak_dbfs']}dBFS | clip={v['clipped_samples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
