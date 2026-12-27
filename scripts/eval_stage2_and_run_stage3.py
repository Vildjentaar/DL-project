"""Evaluate Stage 2 end-to-end runs and execute Stage 3 multi-song MP3 validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from mido import MidiFile, tempo2bpm

import render_listening_pack as rl
from songgen.cover.band_cover import select_lead_key
from songgen.cover.character import parse_chord, source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
M = P / "DL-project-main" / "DL-project-main" / "outputs"
PKG = P / "screened_eval_handoff" / "screened_eval_handoff"
AUDIT_DEPS = P / "DL-project-upstream" / "outputs" / "audit_deps"

PS1 = H / "scripts" / "Cover-Sarki.ps1"
CACHE_DIR = H / "outputs" / "full_song_demo" / "mp3_demo" / "_cache"
RC_OUT = H / "outputs" / "release_candidate_local"
STAGE2_DIR = RC_OUT / "stage2_runs"
STAGE3_DIR = RC_OUT / "stage3_validation"
TIMING_V2_DIR = H / "outputs" / "full_song_demo" / "mp3_timing_v2"

SYNTH = M / r"listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
FONT = AUDIT_DEPS / r"pretty_midi\TimGM6mb.sf2"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

TUB_MID = P / r"data\data\Chumbawamba\Tubthumping.mid"
HEART_MID = P / r"data\data\Heart\Straight_On.mid"
WARRIORS_MP3 = P / "1_Imagine_Dragons_-_Warriors_Official-1466_(mp3.pm).mp3"
KNOCK_MP3 = M / r"cover_audio_pilot\inputs\Josh_Woodward_Knock.mp3"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wav_to_mp3(wav: Path, mp3: Path, bitrate: str = "192k") -> None:
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)


def render_midi_to_mp3(midi_path: Path, wav_path: Path, mp3_path: Path) -> None:
    if mp3_path.exists() and wav_path.exists():
        return
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(SYNTH), "-ni", "-g", "0.6", "-r", "44100", "-F", str(wav_path), str(FONT), str(midi_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wav_to_mp3(wav_path, mp3_path, bitrate="192k")


def audio_qc(wav_path: Path, mp3_path: Path | None = None) -> dict:
    x, sr = sf.read(wav_path, dtype="float64", always_2d=True)
    peak = float(np.max(np.abs(x)))
    clipped = int(np.sum(np.abs(x) >= 0.999))
    hop = sr
    n_win = len(x) // hop
    rms_db = [20 * np.log10(max(float(np.sqrt(np.mean(x[i * hop : (i + 1) * hop] ** 2))), 1e-7)) for i in range(n_win)]
    active_db = [v for v in rms_db if v > -50]
    max_step = 0.0
    max_step_s = None
    for i in range(len(rms_db) - 1):
        if rms_db[i] > -50 and rms_db[i + 1] > -50:
            d = abs(rms_db[i + 1] - rms_db[i])
            if d > max_step:
                max_step = d
                max_step_s = i + 1
    mp3_ok = False
    mp3_dur = None
    if mp3_path is not None and mp3_path.exists():
        info = sf.info(mp3_path)
        mp3_ok = info.frames > 0 and info.samplerate > 0
        mp3_dur = round(info.duration, 2)
    return {
        "playable_wav": len(x) > 0 and sr > 0,
        "playable_mp3": mp3_ok,
        "duration_s": round(len(x) / sr, 2),
        "mp3_duration_s": mp3_dur,
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "clipped_samples": clipped,
        "integrated_lufs": round(rl.lufs(x), 2),
        "max_adjacent_1s_rms_jump_db": round(float(max_step), 2),
        "max_jump_at_s": max_step_s,
    }


def _bar_bpm_stats(cover_mid: Path) -> dict:
    mid = MidiFile(cover_mid)
    tpb = mid.ticks_per_beat
    tempos = []
    tick = 0
    for msg in mid.merged_track:
        tick += msg.time
        if msg.type == "set_tempo":
            tempos.append((tick, float(tempo2bpm(msg.tempo))))
    if not tempos:
        return {"tempo_events": 0, "median_bpm": None, "min_bpm": None, "max_bpm": None, "extreme_jumps": 0, "outlier_bars_gt5pct": 0}
    bpms = [b for _, b in tempos]
    med = float(np.median(bpms))
    extreme = sum(1 for a, b in zip(bpms, bpms[1:]) if max(a, b) / max(min(a, b), 1e-6) >= 1.55)
    bar_outliers = set()
    for tk, b in tempos:
        if abs(b - med) / max(med, 1e-6) > 0.05:
            bar_outliers.add(int(tk // (4 * tpb)) + 1)
    return {
        "tempo_events": len(tempos),
        "median_bpm": round(med, 2),
        "min_bpm": round(min(bpms), 2),
        "max_bpm": round(max(bpms), 2),
        "extreme_jumps": int(extreme),
        "outlier_bars_gt5pct": len(bar_outliers),
    }


def _midi_inferred_ref_chords(midi_path: Path, lead_track: int | None = None) -> tuple[list, int, float]:
    raw = midi_path.read_bytes()
    parts = read_parts(raw)
    total_bars = ceil(max(pos + dur for notes in parts.values() for pos, _, dur in notes) / 16)
    lead_key = select_lead_key(parts, lead_track)
    harmonies = source_harmony(None, parts, lead_key, total_bars * 2, use_markers=False)
    mid = MidiFile(midi_path)
    bpm = next((float(tempo2bpm(m.tempo)) for m in mid.merged_track if m.type == "set_tempo"), 120.0)
    return harmonies, total_bars, bpm


def evaluate_chords_vs_midi_ref(cover_json_path: Path, midi_path: Path, lead_track: int | None = None) -> dict:
    data = json.loads(cover_json_path.read_text(encoding="utf-8"))
    sa = data["source_analysis"]
    preds = sa["chord_estimates"]
    beats = sa["beats_seconds"]
    gt_chords, ref_bars, ref_bpm = _midi_inferred_ref_chords(midi_path, lead_track)

    compared = 0
    root_ok = 0
    rq_ok = 0
    sus4_fifth = 0
    gt_changes = 0
    retained_changes = 0
    prev_gt = None
    prev_pr = None

    for slot, m_str in enumerate(preds):
        b0 = 2 * slot
        b1 = min(len(beats) - 1, b0 + 2)
        if b0 >= len(beats):
            continue
        t_mid = float(0.5 * (beats[b0] + beats[b1]))
        gt_slot = int(t_mid / (2.0 * 60.0 / ref_bpm))
        gt_c = gt_chords[gt_slot] if 0 <= gt_slot < len(gt_chords) else None
        est_c = parse_chord(m_str)
        if gt_c is not None:
            compared += 1
            if est_c is not None and est_c.root == gt_c.root:
                root_ok += 1
                gt_q = "m" if 3 in gt_c.tones else "M" if 4 in gt_c.tones else "5"
                est_q = "m" if 3 in est_c.tones else "M" if 4 in est_c.tones else "5"
                if gt_q == est_q:
                    rq_ok += 1
            elif est_c is not None and "sus4" in m_str and (est_c.root - gt_c.root) % 12 == 7:
                sus4_fifth += 1
            if prev_gt is not None and gt_c.root != prev_gt:
                gt_changes += 1
                if est_c is not None and prev_pr is not None and est_c.root != prev_pr:
                    retained_changes += 1
            prev_gt = gt_c.root
            prev_pr = est_c.root if est_c is not None else None

    n_slots = sum(1 for c in preds if c == "N")
    single_flips = sum(1 for i in range(1, len(preds) - 1) if preds[i] != preds[i - 1] and preds[i - 1] == preds[i + 1] and preds[i] != "N")
    unique_roots = len({parse_chord(c).root for c in preds if parse_chord(c) is not None})
    return {
        "reference_type": "midi_inferred_not_human_gold",
        "reference_bars": ref_bars,
        "reference_bpm": round(ref_bpm, 2),
        "compared_ref_slots": compared,
        "root_accuracy": round(root_ok / compared, 4) if compared else None,
        "root_and_quality_accuracy": round(rq_ok / compared, 4) if compared else None,
        "sus4_fifth_confusions": sus4_fifth,
        "n_slots": n_slots,
        "n_rate": round(n_slots / max(len(preds), 1), 4),
        "true_chord_change_retention": round(retained_changes / gt_changes, 4) if gt_changes else None,
        "gt_changes": gt_changes,
        "single_slot_flips": single_flips,
        "unique_roots": unique_roots,
    }


def observable_chord_stats(cover_json_path: Path) -> dict:
    data = json.loads(cover_json_path.read_text(encoding="utf-8"))
    preds = data["source_analysis"]["chord_estimates"]
    roots = [parse_chord(c).root if parse_chord(c) is not None else None for c in preds]
    n_slots = sum(1 for c in preds if c == "N")
    label_flips = sum(1 for i in range(1, len(preds) - 1) if preds[i] != preds[i - 1] and preds[i - 1] == preds[i + 1] and preds[i] != "N")
    root_flips = sum(1 for i in range(1, len(roots) - 1) if roots[i] != roots[i - 1] and roots[i - 1] == roots[i + 1] and roots[i] is not None)
    max_run = 0
    cur_run = 0
    prev = None
    for r in roots:
        if r is None:
            cur_run = 0
            prev = None
        elif r == prev:
            cur_run += 1
        else:
            cur_run = 1
            prev = r
        max_run = max(max_run, cur_run)
    return {
        "reference_type": "none_observable_only",
        "total_slots": len(preds),
        "n_slots": n_slots,
        "n_rate": round(n_slots / max(len(preds), 1), 4),
        "single_slot_label_flips": label_flips,
        "single_slot_root_flips": root_flips,
        "max_single_root_run_slots": max_run,
        "unique_roots": len({r for r in roots if r is not None}),
        "unique_chords": len(set(preds)),
    }


def summarize_run(out_dir: Path, source_id: str, input_type: str, ref_midi: Path | None = None, elapsed_s: float | None = None, lead_track: int | None = None) -> dict:
    cj = out_dir / "cover.json"
    cmid = out_dir / "cover.mid"
    cwav = out_dir / "cover.wav"
    cmp3 = out_dir / "cover.mp3"
    data = json.loads(cj.read_text(encoding="utf-8"))
    sa = data["source_analysis"]
    planner_sha = data["weights_loaded"]["band_planner"]["sha256"]
    assert planner_sha == EXPECTED_CLEAN_SHA, f"Unexpected planner SHA: {planner_sha}"
    assert not data.get("character_groove_loaded", False), "character_groove must not be loaded"
    assert not data.get("arrangement_density_loaded", False), "arrangement_density must not be loaded"
    td = sa.get("timing_diagnostics") or {}
    audio_info = data.get("audio") or {}
    rec = {
        "source_id": source_id,
        "input_type": input_type,
        "out_dir": str(out_dir),
        "elapsed_s": round(elapsed_s, 2) if elapsed_s is not None else None,
        "chord_mode": sa.get("chord_mode", "legacy"),
        "bars": data["bars"],
        "tempo_reported": data["tempo"],
        "median_bpm_reported": sa.get("median_bpm"),
        "bpm_stats": _bar_bpm_stats(cmid),
        "first_downbeat_s": sa.get("first_downbeat_seconds"),
        "leading_pickup_detected": td.get("leading_pickup_detected"),
        "first_active_audio_s": td.get("first_active_audio_s"),
        "last_active_audio_s": td.get("last_active_audio_s"),
        "beat_repairs": td.get("beat_repairs"),
        "confident_source_chord_slots": data.get("confident_source_chord_slots"),
        "bass_notes_transcribed": sa.get("bass_notes_transcribed"),
        "vocal_backing_balance": audio_info.get("vocal_backing_balance"),
        "lead_audio_preserved": sa.get("lead_audio_preserved"),
        "notes_by_role": data.get("notes_by_role"),
        "weights_loaded": {k: v.get("sha256") for k, v in data.get("weights_loaded", {}).items()},
        "legacy_models_loaded": data.get("legacy_models_loaded", []),
        "cache_hit": sa.get("cache_hit"),
        "chords_eval": evaluate_chords_vs_midi_ref(cj, ref_midi, lead_track=lead_track) if ref_midi else observable_chord_stats(cj),
        "audio_qc": audio_qc(cwav, cmp3) if cwav.exists() else None,
    }
    return rec


def run_ps1(input_path: Path, out_dir: Path, chord_mode: str, beat_guide: Path | None = None, midi_only: bool = False) -> float:
    cmd = [
        "powershell", "-ExecutionPolicy", "Bypass", "-File", str(PS1),
        "-InputPath", str(input_path),
        "-Style", "metal",
        "-CleanD",
        "-ChordMode", chord_mode,
        "-CacheDir", str(CACHE_DIR),
        "-Out", str(out_dir),
    ]
    if beat_guide is not None:
        cmd += ["-BeatGuide", str(beat_guide)]
    if midi_only:
        cmd += ["-MidiOnly"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"PS1 failed ({out_dir}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return dt


def main() -> int:
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"stage2_end_to_end": {}, "stage3_additional_songs": {}}

    # 1. Summarize Stage 2 runs vs timing_v2 legacy baselines
    stage2_pairs = [
        ("tubthumping_auto_legacy", TIMING_V2_DIR / "roundtrip_tubthumping_auto", "starock:Chumbawamba/Tubthumping.mid", "controlled_midi_mp3_roundtrip_auto", TUB_MID),
        ("tubthumping_auto_bass_only", STAGE2_DIR / "tubthumping_auto_bass_only", "starock:Chumbawamba/Tubthumping.mid", "controlled_midi_mp3_roundtrip_auto", TUB_MID),
        ("tubthumping_beat_guided_legacy", TIMING_V2_DIR / "roundtrip_tubthumping_beat_guided", "starock:Chumbawamba/Tubthumping.mid", "controlled_midi_mp3_roundtrip_beat_guided", TUB_MID),
        ("tubthumping_beat_guided_bass_only", STAGE2_DIR / "tubthumping_beat_guided_bass_only", "starock:Chumbawamba/Tubthumping.mid", "controlled_midi_mp3_roundtrip_beat_guided", TUB_MID),
        ("knock_auto_legacy", TIMING_V2_DIR / "real_mp3_josh_woodward_knock", "local:Josh_Woodward_Knock.mp3", "real_mp3_auto", None),
        ("knock_auto_bass_only", STAGE2_DIR / "knock_auto_bass_only", "local:Josh_Woodward_Knock.mp3", "real_mp3_auto", None),
        ("knock_auto_bass_only_cache_check", STAGE2_DIR / "knock_auto_bass_only_cache_check", "local:Josh_Woodward_Knock.mp3", "real_mp3_auto_midi_only_cache_check", None),
    ]
    for name, d, sid, itype, rmid in stage2_pairs:
        lt = 6 if rmid == TUB_MID else None
        report["stage2_end_to_end"][name] = summarize_run(d, sid, itype, rmid, lead_track=lt)
        print(f"[Stage2] {name}: bars={report['stage2_end_to_end'][name]['bars']} mode={report['stage2_end_to_end'][name]['chord_mode']} cache={report['stage2_end_to_end'][name]['cache_hit']} eval={report['stage2_end_to_end'][name]['chords_eval']}")

    # 2. Verify Heart - Straight On is motif_dev and render controlled source MP3
    splits = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet").set_index("composition_id")
    songs = pd.read_parquet(PKG / "data/unified-v1.songs.parquet").set_index("composition_id")
    h_comp = "starock:Heart/Straight_On.mid"
    assert splits.loc[h_comp, "split"] == "motif_dev", f"Heart split is {splits.loc[h_comp, 'split']}"
    assert sha256_file(HEART_MID) == songs.loc[h_comp, "sha256"], "Heart SHA-256 mismatch"
    heart_wav = STAGE3_DIR / "source_heart_straight_on_rendered.wav"
    heart_mp3 = STAGE3_DIR / "source_heart_straight_on_rendered.mp3"
    print("[Stage3] Rendering Heart - Straight On source MIDI -> MP3 ...")
    render_midi_to_mp3(HEART_MID, heart_wav, heart_mp3)

    # 3. Run Stage 3 Additional Song 1: Imagine Dragons - Warriors (real MP3, strong quiet/loud contrast)
    for mode in ("legacy", "bass_only"):
        key = f"warriors_auto_{mode}"
        od = STAGE3_DIR / key
        print(f"[Stage3] Running {key} ...")
        dt = run_ps1(WARRIORS_MP3, od, mode)
        report["stage3_additional_songs"][key] = summarize_run(od, "local:1_Imagine_Dragons_-_Warriors_Official-1466_(mp3.pm).mp3", "real_mp3_auto", None, dt)
        print(f"  done in {dt:.1f}s: bars={report['stage3_additional_songs'][key]['bars']} bpm={report['stage3_additional_songs'][key]['bpm_stats']} eval={report['stage3_additional_songs'][key]['chords_eval']}")

    # 4. Run Stage 3 Additional Song 2: Heart - Straight On (controlled MIDI->MP3 round-trip, auto & separate beat-guided)
    for guide_tag, guide_path, itype in [
        ("auto", None, "controlled_midi_mp3_roundtrip_auto"),
        ("beat_guided", HEART_MID, "controlled_midi_mp3_roundtrip_beat_guided"),
    ]:
        for mode in ("legacy", "bass_only"):
            key = f"heart_{guide_tag}_{mode}"
            od = STAGE3_DIR / key
            print(f"[Stage3] Running {key} ...")
            dt = run_ps1(heart_mp3, od, mode, beat_guide=guide_path)
            report["stage3_additional_songs"][key] = summarize_run(od, h_comp, itype, HEART_MID, dt, lead_track=5)
            print(f"  done in {dt:.1f}s: bars={report['stage3_additional_songs'][key]['bars']} bpm={report['stage3_additional_songs'][key]['bpm_stats']} eval={report['stage3_additional_songs'][key]['chords_eval']}")

    out_json = STAGE3_DIR / "stage3_validation_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Stage3] Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
