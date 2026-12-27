"""Guitar Quality v1: Controlled Timbre (Bank / Stereo Doubling / Palm Mutes) vs MIDI Articulation Study.

Control: Mode E + melodic_v2 + band_planner_clean_v2.pt (SHA-256 ac2f52b3...).
Outputs: outputs/arrangement_quality_v1/guitar/
Zero new training, zero downloads, zero default changes, zero listening claims from metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tempo2bpm

from run_v3_symbolic_evaluation import MOTIF_DEV_SONGS, symbolic_midi_check
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony, track_pitch_events
from songgen.cover.performance import render_mix, soundfont_preset
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
MAIN_OUT = P / "DL-project-main/DL-project-main/outputs"
UP_OUT = P / "DL-project-upstream/outputs"

CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

SYNTH = MAIN_OUT / r"listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe"
GM_SF2 = UP_OUT / r"audit_deps\pretty_midi\TimGM6mb.sf2"
DIST2_SF2 = MAIN_OUT / r"audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2"
CLEAN_SF2 = MAIN_OUT / r"audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2"
DRUMS_SF2 = MAIN_OUT / r"audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2"
PALM_MUTES = MAIN_OUT / r"guitar_techs\palm_mutes.npz"

OUT = H / "outputs/arrangement_quality_v1/guitar"
SYNTH_SRC = OUT / "sources/synth_guitar_study_8bar.mid"
RENDERS_DIR = OUT / "renders"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_original_synthetic_midi(path: Path) -> Path:
    """Create an original 8-bar 4/4 rock/metal test MIDI (124 BPM):
    - Bars 1-4: sparse low-energy verse (Am -> F -> C -> G/E mid-bar change in bar 4)
    - Bars 5-8: driving high-energy chorus (Em -> C -> G -> D)
    - Clear monophonic vocal-range lead, bass, chords, and drums.
    """
    tpb = 480
    step = tpb // 4  # 120 ticks per 16th
    mid = MidiFile(ticks_per_beat=tpb)
    meta = MidiTrack()
    meta.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta.append(MetaMessage("set_tempo", tempo=bpm2tempo(124), time=0))
    meta.append(MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta)

    def add_track(name, ch, prog, notes_list):
        tr = MidiTrack()
        tr.name = name
        if ch != 9:
            tr.append(Message("program_change", channel=ch, program=prog, time=0))
        evs = []
        for s_step, dur_steps, pitch, vel in notes_list:
            t0 = s_step * step
            t1 = (s_step + dur_steps) * step
            evs.append((t0, 1, pitch, vel))
            evs.append((t1, 0, pitch, 0))
        evs.sort(key=lambda x: (x[0], x[1]))
        prev = 0
        for tk, on, p, v in evs:
            tr.append(Message("note_on" if on else "note_off", channel=ch, note=p, velocity=v, time=tk - prev))
            prev = tk
        tr.append(MetaMessage("end_of_track", time=max(0, 8 * 16 * step - prev)))
        mid.tracks.append(tr)

    # Lead melody (channel 0, prog 80)
    lead = [
        # Verse bars 1-4
        (0, 4, 69, 92), (4, 2, 72, 88), (6, 4, 71, 90), (12, 4, 69, 86),
        (16, 4, 65, 90), (20, 4, 69, 92), (24, 6, 67, 88),
        (32, 4, 64, 90), (36, 2, 67, 88), (38, 4, 72, 94), (44, 4, 71, 88),
        (48, 4, 67, 90), (52, 4, 71, 92), (56, 6, 74, 96),
        # Chorus bars 5-8
        (64, 4, 76, 102), (68, 2, 74, 96), (70, 2, 71, 98), (72, 4, 76, 104), (76, 4, 79, 106),
        (80, 4, 76, 102), (84, 4, 72, 98), (88, 6, 74, 100),
        (96, 4, 79, 106), (100, 2, 76, 100), (102, 2, 74, 98), (104, 4, 71, 100), (108, 4, 74, 102),
        (112, 6, 74, 104), (118, 2, 76, 100), (120, 8, 74, 108),
    ]
    # Backing chords (channel 1, prog 29) — sparse in bars 1-4, dense in bars 5-8
    verse_chords = [
        (0, 16, (57, 60, 64)),   # Am
        (16, 16, (53, 57, 60)),  # F
        (32, 16, (48, 52, 55)),  # C
        (48, 8, (55, 59, 62)),   # G (first half bar 4)
        (56, 8, (52, 55, 59)),   # Em (second half bar 4 -> mid-bar chord change!)
    ]
    backing = []
    for st, d, pitches in verse_chords:
        for p in pitches:
            backing.append((st, d - 1, p, 78))
    chorus_chords = [(64, (52, 55, 59)), (80, (48, 52, 55)), (96, (55, 59, 62)), (112, (50, 54, 57))]
    for base, pitches in chorus_chords:
        for off in (0, 4, 6, 8, 12, 14):
            for p in pitches:
                backing.append((base + off, 2, p, 98 if off in (0, 8) else 84))

    # Bass (channel 2, prog 33)
    bass = [(0, 8, 45, 86), (8, 8, 45, 80), (16, 8, 41, 86), (24, 8, 41, 80),
            (32, 8, 36, 86), (40, 8, 36, 80), (48, 8, 43, 88), (56, 8, 40, 88)]
    for base, root_b in ((64, 40), (80, 36), (96, 43), (112, 38)):
        for off in (0, 2, 4, 6, 8, 10, 12, 14):
            bass.append((base + off, 2, root_b, 102 if off in (0, 8) else 86))

    # Drums (channel 9) — sparse bars 1-4, full bars 5-8
    drums = []
    for b in range(4):
        base = b * 16
        drums.extend([(base, 1, 36, 92), (base + 4, 1, 38, 88), (base + 8, 1, 36, 88), (base + 12, 1, 38, 90)])
        for off in (0, 4, 8, 12):
            drums.append((base + off, 1, 42, 74))
    for b in range(4, 8):
        base = b * 16
        drums.extend([(base, 1, 36, 110), (base + 4, 1, 38, 108), (base + 6, 1, 36, 96),
                      (base + 8, 1, 36, 108), (base + 10, 1, 36, 94), (base + 12, 1, 38, 112)])
        for off in (0, 2, 4, 6, 8, 10, 12, 14):
            drums.append((base + off, 1, 46 if off % 4 == 0 else 42, 92 if off % 4 == 0 else 78))

    add_track("Lead", 0, 80, lead)
    add_track("Backing", 1, 29, backing)
    add_track("Bass", 2, 33, bass)
    add_track("Drums", 9, 0, drums)
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)
    return path


def active_rms(audio: np.ndarray, rate: int) -> float:
    hop = rate // 20  # 50 ms
    trim = audio[: len(audio) // hop * hop]
    if not len(trim):
        return 0.0
    r = np.sqrt(np.mean(trim.reshape(-1, hop, 2) ** 2, axis=(1, 2)))
    act = r[r > max(1e-4, 0.12 * float(r.max(initial=0.0)))]
    return float(np.sqrt(np.mean(act ** 2))) if len(act) else 0.0


def match_equal_loudness(src_wav: Path, dst_wav: Path, target_dbfs: float = -14.0) -> dict:
    audio, rate = sf.read(src_wav, dtype="float32", always_2d=True)
    cur_rms = active_rms(audio, rate)
    target_lin = 10.0 ** (target_dbfs / 20.0)
    raw_gain = target_lin / max(cur_rms, 1e-6)
    peak_after = float(np.abs(audio * raw_gain).max())
    # Keep >= 0.3 dB headroom (<= 0.966) so equal-loudness copies never clip
    if peak_after > 0.966:
        raw_gain *= 0.966 / peak_after
    scaled = (audio * raw_gain).astype(np.float32)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst_wav, scaled, rate, subtype="PCM_24")
    return {
        "gain_db": round(float(20.0 * np.log10(max(raw_gain, 1e-9))), 3),
        "active_rms_dbfs_before": round(float(20.0 * np.log10(max(cur_rms, 1e-9))), 2),
        "active_rms_dbfs_after": round(float(20.0 * np.log10(max(active_rms(scaled, rate), 1e-9))), 2),
        "peak_dbfs_after": round(float(20.0 * np.log10(max(float(np.abs(scaled).max()), 1e-9))), 2),
    }


def analyze_audio_mix(render_dir: Path, eq_cover_wav: Path) -> dict:
    """Measure vocal/lead masking, clipping, stereo/mono collapse, sudden jumps, and guitar dynamics."""
    cover, rate = sf.read(eq_cover_wav, dtype="float32", always_2d=True)
    guitars, _ = sf.read(render_dir / "guitars.wav", dtype="float32", always_2d=True)
    lead, _ = sf.read(render_dir / "lead.wav", dtype="float32", always_2d=True)

    # 1. Clipping & headroom on equal-loudness cover and raw guitars
    raw_cover, _ = sf.read(render_dir / "cover.wav", dtype="float32", always_2d=True)
    raw_peak = float(np.abs(raw_cover).max())
    clipped_samples_raw = int(np.sum(np.abs(raw_cover) >= 0.999))
    eq_peak = float(np.abs(cover).max())
    clipped_samples_eq = int(np.sum(np.abs(cover) >= 0.999))

    # 2. Spectral band occupancy of rhythm guitars (vocal/lead band: 300-3000 Hz & presence 1000-4000 Hz)
    g_mono = guitars.mean(axis=1)
    n_fft = 1 << int(np.ceil(np.log2(max(2048, len(g_mono)))))
    spec = np.abs(np.fft.rfft(g_mono, n=min(n_fft, 1 << 20))) ** 2
    freqs = np.fft.rfftfreq(min(n_fft, 1 << 20), d=1.0 / rate)
    tot_pow = float(np.sum(spec)) + 1e-12
    band_low = float(np.sum(spec[(freqs >= 80) & (freqs < 300)]) / tot_pow)
    band_vocal_core = float(np.sum(spec[(freqs >= 300) & (freqs < 3000)]) / tot_pow)
    band_presence = float(np.sum(spec[(freqs >= 1000) & (freqs < 4000)]) / tot_pow)
    band_fizz = float(np.sum(spec[freqs >= 4000]) / tot_pow)
    centroid_hz = float(np.sum(freqs * spec) / tot_pow)

    # 3. Guitar-to-lead ratio during active lead frames (50 ms frames)
    hop = rate // 20
    n_frames = min(len(guitars), len(lead)) // hop
    g_frm = np.sqrt(np.mean(guitars[: n_frames * hop].reshape(n_frames, hop, 2) ** 2, axis=(1, 2)))
    l_frm = np.sqrt(np.mean(lead[: n_frames * hop].reshape(n_frames, hop, 2) ** 2, axis=(1, 2)))
    c_frm = np.sqrt(np.mean(cover[: n_frames * hop].reshape(n_frames, hop, 2) ** 2, axis=(1, 2)))
    lead_active = l_frm > max(1e-4, 0.15 * float(l_frm.max(initial=0.0)))
    if np.any(lead_active):
        g_vs_l_db = 20.0 * np.log10(np.maximum(g_frm[lead_active], 1e-7) / np.maximum(l_frm[lead_active], 1e-7))
        g_vs_l_med_db = float(np.median(g_vs_l_db))
        g_vs_l_p90_db = float(np.quantile(g_vs_l_db, 0.90))
    else:
        g_vs_l_med_db = g_vs_l_p90_db = None

    # 4. Stereo vs mono level difference & L/R correlation on guitars.wav and cover.wav
    def stereo_stats(arr: np.ndarray) -> dict:
        rms_st = float(np.sqrt(np.mean(arr ** 2)))
        mono = 0.5 * (arr[:, 0] + arr[:, 1])
        rms_mo = float(np.sqrt(np.mean(mono ** 2)))
        diff_db = float(20.0 * np.log10(max(rms_mo, 1e-9) / max(rms_st, 1e-9)))
        s_l, s_r = float(arr[:, 0].std()), float(arr[:, 1].std())
        corr = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]) if (s_l > 1e-8 and s_r > 1e-8) else 1.0
        side = 0.5 * (arr[:, 0] - arr[:, 1])
        side_ratio = float(np.sqrt(np.mean(side ** 2)) / max(rms_st, 1e-9))
        return {
            "mono_minus_stereo_db": round(diff_db, 3),
            "lr_corr": round(corr, 4),
            "side_to_stereo_ratio": round(side_ratio, 4),
        }

    # 5. Sudden level jumps (50 ms frame-to-frame dB delta across active frames) & guitar dynamic range / crest
    def jump_stats(frm: np.ndarray) -> dict:
        floor = max(1e-4, 0.08 * float(frm.max(initial=0.0)))
        act = frm >= floor
        pair_act = act[:-1] & act[1:]
        if not np.any(pair_act):
            return {"max_jump_db": 0.0, "p99_jump_db": 0.0}
        db_deltas = np.abs(20.0 * np.log10(np.maximum(frm[1:][pair_act], 1e-7) / np.maximum(frm[:-1][pair_act], 1e-7)))
        return {
            "max_jump_db": round(float(db_deltas.max()), 2),
            "p99_jump_db": round(float(np.quantile(db_deltas, 0.99)), 2),
        }

    g_act = g_frm[g_frm > max(1e-4, 0.08 * float(g_frm.max(initial=0.0)))]
    g_mod_depth_db = round(float(20.0 * np.log10(max(float(np.quantile(g_act, 0.90)), 1e-7) / max(float(np.quantile(g_act, 0.10)), 1e-7))), 2) if len(g_act) >= 4 else 0.0
    g_crest_db = round(float(20.0 * np.log10(max(float(np.abs(guitars).max()), 1e-7) / max(active_rms(guitars, rate), 1e-7))), 2)

    return {
        "raw_cover_peak_dbfs": round(float(20.0 * np.log10(max(raw_peak, 1e-9))), 2),
        "raw_clipped_samples": clipped_samples_raw,
        "eq_cover_peak_dbfs": round(float(20.0 * np.log10(max(eq_peak, 1e-9))), 2),
        "eq_clipped_samples": clipped_samples_eq,
        "guitar_spectral_bands": {
            "low_80_300hz": round(band_low, 4),
            "vocal_core_300_3000hz": round(band_vocal_core, 4),
            "presence_1000_4000hz": round(band_presence, 4),
            "high_4000hz_plus": round(band_fizz, 4),
            "spectral_centroid_hz": round(centroid_hz, 1),
        },
        "guitar_vs_lead_active_db": {
            "median_db": round(g_vs_l_med_db, 2) if g_vs_l_med_db is not None else None,
            "p90_db": round(g_vs_l_p90_db, 2) if g_vs_l_p90_db is not None else None,
        },
        "guitar_stereo": stereo_stats(guitars),
        "cover_stereo": stereo_stats(cover),
        "guitar_level_jumps": jump_stats(g_frm),
        "cover_level_jumps": jump_stats(c_frm),
        "guitar_crest_db": g_crest_db,
        "guitar_active_p90_p10_db": g_mod_depth_db,
    }


def extract_track_events(mid_path: Path) -> dict[str, list[tuple[int, int, int, int]]]:
    mid = MidiFile(mid_path)
    out = {}
    for tr in mid.tracks[1:]:
        tick = 0
        active = defaultdict(list)
        evs = []
        for m in tr:
            tick += m.time
            if m.type == "note_on" and m.velocity > 0:
                active[(m.channel, m.note)].append((tick, m.velocity))
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                st = active.get((m.channel, m.note))
                if st:
                    t0, vel = st.pop(0)
                    evs.append((t0, tick - t0, m.note, vel))
        evs.sort()
        out[tr.name] = evs
    return out


def analyze_rhythm_midi_articulation(mid_path: Path, tempo: int) -> dict:
    """Measure rhythm-guitar duration distribution by attack class, sustain/mute balance, and overlaps."""
    mid = MidiFile(mid_path)
    tpb = mid.ticks_per_beat
    step_ticks = tpb / 4.0
    ms_per_tick = (60_000.0 / tempo) / tpb
    evs = extract_track_events(mid_path).get("rhythm", [])
    if not evs:
        return {"n_notes": 0}

    # Check same-pitch overlaps
    by_pitch = defaultdict(list)
    for t0, dur, p, vel in evs:
        by_pitch[p].append((t0, t0 + dur))
    overlaps = 0
    for spans in by_pitch.values():
        spans.sort()
        for a, b in zip(spans, spans[1:]):
            if b[0] < a[1]:
                overlaps += 1

    # Group into chord attacks (within tpb // 24)
    tol = max(1, tpb // 24)
    clusters = []
    for ev in evs:
        if clusters and ev[0] - clusters[-1][0][0] <= tol:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])

    # Classify each chord attack by duration in 16ths:
    # mute <= 1.45 sixteenths, open in (1.45, 5.2], sustain > 5.2 sixteenths (or phrase_end on bar%4==3 & pos>=12)
    buckets = defaultdict(list)
    vel_buckets = defaultdict(list)
    attack_signatures = []
    for cl in clusters:
        t_min = min(x[0] for x in cl)
        step_idx = round(t_min / step_ticks)
        pitches = tuple(sorted({x[2] for x in cl}))
        dur_steps = float(np.median([x[1] for x in cl])) / step_ticks
        dur_ms = float(np.median([x[1] for x in cl])) * ms_per_tick
        vel_max = max(x[3] for x in cl)
        attack_signatures.append((step_idx, pitches))
        is_pe = (step_idx // 16) % 4 == 3 and (step_idx % 16) >= 12
        if dur_steps <= 1.45:
            kind = "mute"
        elif is_pe:
            kind = "phrase_end"
        elif dur_steps <= 5.2:
            kind = "open"
        else:
            kind = "sustain"
        buckets[kind].append((dur_steps, dur_ms))
        vel_buckets[kind].append(vel_max)

    n_cl = len(clusters)
    dist = {}
    for k in ("mute", "open", "sustain", "phrase_end"):
        vals = buckets.get(k, [])
        vels = vel_buckets.get(k, [])
        dist[k] = {
            "count": len(vals),
            "pct_attacks": round(100.0 * len(vals) / n_cl, 1) if n_cl else 0.0,
            "mean_dur_16ths": round(float(np.mean([v[0] for v in vals])), 2) if vals else None,
            "min_dur_16ths": round(float(np.min([v[0] for v in vals])), 2) if vals else None,
            "max_dur_16ths": round(float(np.max([v[0] for v in vals])), 2) if vals else None,
            "mean_dur_ms": round(float(np.mean([v[1] for v in vals])), 1) if vals else None,
            "mean_vel": round(float(np.mean(vels)), 1) if vels else None,
        }

    open_or_sus = [v[0] for k in ("open", "sustain") for v in buckets.get(k, [])]
    mute_durs = [v[0] for v in buckets.get("mute", [])]
    open_vels = [v for k in ("open", "sustain") for v in vel_buckets.get(k, [])]
    mute_vels = vel_buckets.get("mute", [])
    return {
        "n_notes": len(evs),
        "n_chord_attacks": n_cl,
        "same_pitch_overlaps": overlaps,
        "by_attack_kind": dist,
        "mute_to_open_dur_ratio": round(float(np.mean(mute_durs) / np.mean(open_or_sus)), 3) if (mute_durs and open_or_sus) else None,
        "open_minus_mute_vel": round(float(np.mean(open_vels) - np.mean(mute_vels)), 1) if (mute_vels and open_vels) else None,
        "_attack_signatures": attack_signatures,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean planner SHA mismatch: {clean_sha}"
    planner = band_cover.load_planner(CLEAN_CKPT)

    # 0. Build original synthetic MIDI & define 3 test cases (2 independent motif_dev + 1 synthetic)
    build_original_synthetic_midi(SYNTH_SRC)
    test_cases = [
        {"tag": "motif_dev_buddy_holly", "label": "Buddy Holly — That'll Be The Day (bars 1-16)",
         "path": MOTIF_DEV_SONGS[1]["path"], "start_bar": 1, "bars": 16, "kind": "motif_dev"},
        {"tag": "motif_dev_depeche_mode", "label": "Depeche Mode — People Are People (bars 17-32)",
         "path": MOTIF_DEV_SONGS[0]["path"], "start_bar": 17, "bars": 16, "kind": "motif_dev"},
        {"tag": "synthetic_rock_8bar", "label": "Original Synthetic Rock/Metal Study (bars 1-8)",
         "path": SYNTH_SRC, "start_bar": 1, "bars": 8, "kind": "synthetic"},
    ]

    # 1. Asset inventory
    with np.load(PALM_MUTES, allow_pickle=False) as d:
        pm_info = {
            "path": str(PALM_MUTES),
            "size_mb": round(PALM_MUTES.stat().st_size / 1e6, 2),
            "takes": int(d["samples"].shape[0]),
            "duration_ms": round(float(d["samples"].shape[1] / int(d["rate"]) * 1000.0), 1),
            "rate": int(d["rate"]),
            "distinct_pitches": len(set(d["pitches"].tolist())),
            "pitch_range": [int(d["pitches"].min()), int(d["pitches"].max())],
        }
    assets = {
        "planner_checkpoint": str(CLEAN_CKPT),
        "planner_sha256": clean_sha,
        "synth": str(SYNTH),
        "soundfonts": {
            "TimGM6mb": {"path": str(GM_SF2), "size_mb": round(GM_SF2.stat().st_size / 1e6, 2), "preset": list(soundfont_preset(GM_SF2, False))},
            "EGuitarFSBS-dist2": {"path": str(DIST2_SF2), "size_mb": round(DIST2_SF2.stat().st_size / 1e6, 2), "preset": list(soundfont_preset(DIST2_SF2, False))},
            "EGuitarFSBS-clean": {"path": str(CLEAN_SF2), "size_mb": round(CLEAN_SF2.stat().st_size / 1e6, 2), "preset": list(soundfont_preset(CLEAN_SF2, False))},
            "MuldjordKit": {"path": str(DRUMS_SF2), "size_mb": round(DRUMS_SF2.stat().st_size / 1e6, 2), "preset": list(soundfont_preset(DRUMS_SF2, True))},
        },
        "palm_mutes_bank": pm_info,
    }

    # 2. Generate control (legacy) and candidate (articulated_v1) MIDIs + run Timbre & Articulation experiments
    timbre_conditions = [
        ("T0_gm_mono", {"drums": DRUMS_SF2}, None, "standard"),
        ("T1_dist2_mono", {"drums": DRUMS_SF2, "guitar": DIST2_SF2}, None, "standard"),
        ("T2_dist2_stereo", {"drums": DRUMS_SF2, "guitar": DIST2_SF2}, None, "stereo_double"),
        ("T3_dist2_stereo_palm_mute", {"drums": DRUMS_SF2, "guitar": DIST2_SF2}, PALM_MUTES, "stereo_palm_mute"),
        ("T4_clean_mono", {"drums": DRUMS_SF2, "guitar": CLEAN_SF2}, None, "standard"),
    ]

    timbre_results = {}
    articulation_results = {}
    combined_results = {}

    for tc in test_cases:
        tag = tc["tag"]
        src_path = tc["path"]
        start_bar = tc["start_bar"]
        bars = tc["bars"]
        raw = src_path.read_bytes()
        parts = read_parts(raw)
        lead_key, lead_mode = band_cover.select_lead_key_for_window(parts, None, start_bar, bars)
        all_lead = monophonic(parts[lead_key])
        s0 = (start_bar - 1) * 16
        e0 = s0 + bars * 16
        win_lead = [(p - s0, pt, min(d, e0 - p)) for p, pt, d in all_lead if s0 <= p < e0]
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

        cdir = RENDERS_DIR / tag
        cdir.mkdir(parents=True, exist_ok=True)
        mid_p0 = cdir / "P0_modeE_legacy.mid"
        mid_p1 = cdir / "P1_modeE_articulated_v1.mid"

        meta_p0 = band_cover.write_source_aware_cover(
            mid_p0, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", start_bar=start_bar, use_markers=False, full_song=(bars >= 16),
            add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="legacy",
        )
        meta_p1 = band_cover.write_source_aware_cover(
            mid_p1, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", start_bar=start_bar, use_markers=False, full_song=(bars >= 16),
            add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="articulated_v1",
        )

        # --- Timbre experiment (FIXED MIDI = mid_p0, FIXED drums/bass/lead, ONLY rhythm guitar timbre changes) ---
        timbre_results[tag] = {"label": tc["label"], "tempo": tempo, "bars": bars, "lead_mode": lead_mode, "conditions": {}}
        for tname, banks, mbank, prof in timbre_conditions:
            tdir = cdir / f"timbre_{tname}"
            tdir.mkdir(parents=True, exist_ok=True)
            rmeta = render_mix(mid_p0, tdir, SYNTH, GM_SF2, style="metal", banks=banks, mute_bank=mbank, guitar_render_profile=prof)
            eq_wav = cdir / f"eq_{tname}_P0.wav"
            eq_info = match_equal_loudness(tdir / "cover.wav", eq_wav)
            audio_metrics = analyze_audio_mix(tdir, eq_wav)
            timbre_results[tag]["conditions"][tname] = {
                "render_profile": prof,
                "guitar_bank": banks.get("guitar", GM_SF2).name,
                "palm_mutes_used": mbank.name if mbank else None,
                "eq_wav": str(eq_wav),
                "loudness_match": eq_info,
                "stem_gain": {k: round(float(v), 4) for k, v in rmeta["stem_gain"].items()},
                "metrics": audio_metrics,
            }

        # --- MIDI Articulation experiment (FIXED renderer T1_dist2_mono AND T3_dist2_stereo_palm_mute) ---
        ev_p0 = extract_track_events(mid_p0)
        ev_p1 = extract_track_events(mid_p1)
        art_p0 = analyze_rhythm_midi_articulation(mid_p0, tempo)
        art_p1 = analyze_rhythm_midi_articulation(mid_p1, tempo)
        sym_p0 = symbolic_midi_check(mid_p0, src_path, lead_key, start_bar, bars)
        sym_p1 = symbolic_midi_check(mid_p1, src_path, lead_key, start_bar, bars)

        p0_sigs = art_p0.pop("_attack_signatures")
        p1_sigs = art_p1.pop("_attack_signatures")

        # Render P1 on FIXED control bank (T1_dist2_mono) to isolate MIDI articulation alone
        p1_t1_dir = cdir / "art_P1_on_T1_dist2_mono"
        p1_t1_dir.mkdir(parents=True, exist_ok=True)
        render_mix(mid_p1, p1_t1_dir, SYNTH, GM_SF2, style="metal", banks={"drums": DRUMS_SF2, "guitar": DIST2_SF2}, guitar_render_profile="standard")
        eq_p1_t1 = cdir / "eq_T1_dist2_mono_P1.wav"
        eq_p1_t1_info = match_equal_loudness(p1_t1_dir / "cover.wav", eq_p1_t1)
        m_p1_t1 = analyze_audio_mix(p1_t1_dir, eq_p1_t1)

        # Render P1 on candidate timbre (T3_dist2_stereo_palm_mute) for combined candidate verification
        p1_t3_dir = cdir / "combined_P1_on_T3_stereo_palm_mute"
        p1_t3_dir.mkdir(parents=True, exist_ok=True)
        render_mix(mid_p1, p1_t3_dir, SYNTH, GM_SF2, style="metal", banks={"drums": DRUMS_SF2, "guitar": DIST2_SF2}, mute_bank=PALM_MUTES, guitar_render_profile="stereo_palm_mute")
        eq_p1_t3 = cdir / "eq_T3_stereo_palm_mute_P1.wav"
        eq_p1_t3_info = match_equal_loudness(p1_t3_dir / "cover.wav", eq_p1_t3)
        m_p1_t3 = analyze_audio_mix(p1_t3_dir, eq_p1_t3)

        articulation_results[tag] = {
            "label": tc["label"],
            "tempo": tempo,
            "bars": bars,
            "invariants": {
                "rhythm_pitch_and_attack_steps_exact_match": p0_sigs == p1_sigs,
                "lead_events_exact_match": ev_p0.get("lead") == ev_p1.get("lead"),
                "bass_events_exact_match": ev_p0.get("bass") == ev_p1.get("bass"),
                "drums_events_exact_match": ev_p0.get("drums") == ev_p1.get("drums"),
                "P0_symbolic_clean": sym_p0["lead_exact_match"] and sym_p0["tempo_map_exact_match"] and sym_p0["same_pitch_overlaps_non_lead"] == 0 and sym_p0["dangling_unclosed_notes"] == 0,
                "P1_symbolic_clean": sym_p1["lead_exact_match"] and sym_p1["tempo_map_exact_match"] and sym_p1["same_pitch_overlaps_non_lead"] == 0 and sym_p1["dangling_unclosed_notes"] == 0,
            },
            "P0_legacy_midi": art_p0,
            "P1_articulated_v1_midi": art_p1,
            "audio_on_fixed_T1_dist2_mono": {
                "P0_legacy": timbre_results[tag]["conditions"]["T1_dist2_mono"]["metrics"],
                "P1_articulated_v1": m_p1_t1,
                "P1_eq_wav": str(eq_p1_t1),
                "P1_loudness_match": eq_p1_t1_info,
            },
        }
        combined_results[tag] = {
            "P0_T1_control_eq_wav": timbre_results[tag]["conditions"]["T1_dist2_mono"]["eq_wav"],
            "P1_T3_candidate_eq_wav": str(eq_p1_t3),
            "P1_T3_loudness_match": eq_p1_t3_info,
            "P1_T3_metrics": m_p1_t3,
        }

    # 3. Full-song solo invariance check on the 2 independent motif_dev songs (P0 vs P1 with add_solo=True, melodic_v2)
    full_song_solo_checks = {}
    for tc in test_cases[:2]:
        tag = tc["tag"]
        src_path = tc["path"]
        raw = src_path.read_bytes()
        parts = read_parts(raw)
        lead_key = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lead_key])
        total_bars = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))
        fdir = RENDERS_DIR / tag / "full_song_solo_check"
        fdir.mkdir(parents=True, exist_ok=True)
        m0 = fdir / "full_P0_legacy.mid"
        m1 = fdir / "full_P1_articulated_v1.mid"
        meta0 = band_cover.write_source_aware_cover(
            m0, planner, src_mid, parts, lead_key, all_lead, total_bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="legacy",
        )
        meta1 = band_cover.write_source_aware_cover(
            m1, planner, src_mid, parts, lead_key, all_lead, total_bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            guitar_articulation="articulated_v1",
        )
        e0, e1 = extract_track_events(m0), extract_track_events(m1)
        a0, a1 = analyze_rhythm_midi_articulation(m0, tempo), analyze_rhythm_midi_articulation(m1, tempo)
        s0, s1 = a0.pop("_attack_signatures"), a1.pop("_attack_signatures")
        full_song_solo_checks[tag] = {
            "total_bars": total_bars,
            "solo_window": meta0["solo_window_one_based"],
            "solo_notes": meta0["solo_notes"],
            "lead_exact_match": e0.get("lead") == e1.get("lead"),
            "solo_exact_match": e0.get("guitar_feature") == e1.get("guitar_feature"),
            "bass_exact_match": e0.get("bass") == e1.get("bass"),
            "drums_exact_match": e0.get("drums") == e1.get("drums"),
            "rhythm_pitch_and_attack_exact_match": s0 == s1,
            "P0_overlaps": a0["same_pitch_overlaps"],
            "P1_overlaps": a1["same_pitch_overlaps"],
            "P0_mute_to_open_dur_ratio": a0["mute_to_open_dur_ratio"],
            "P1_mute_to_open_dur_ratio": a1["mute_to_open_dur_ratio"],
            "P0_open_minus_mute_vel": a0["open_minus_mute_vel"],
            "P1_open_minus_mute_vel": a1["open_minus_mute_vel"],
        }

    elapsed = round(time.perf_counter() - t_start, 2)
    report = {
        "elapsed_s": elapsed,
        "assets": assets,
        "timbre_experiment_fixed_midi": timbre_results,
        "midi_articulation_experiment_fixed_renderer": articulation_results,
        "combined_candidate_P1_on_T3": combined_results,
        "full_song_solo_invariance_checks": full_song_solo_checks,
    }
    (OUT / "guitar_quality_v1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console summary
    print(f"=== GUITAR QUALITY V1 DONE in {elapsed}s ===")
    for tag in timbre_results:
        print(f"\n--- {tag} (TIMBRE, fixed MIDI) ---")
        for tn, td in timbre_results[tag]["conditions"].items():
            m = td["metrics"]
            sb = m["guitar_spectral_bands"]
            print(
                f"  {tn:26s} | voc300-3k={sb['vocal_core_300_3000hz']:.3f} pres1-4k={sb['presence_1000_4000hz']:.3f} "
                f"cent={sb['spectral_centroid_hz']:6.0f}Hz | g/l={m['guitar_vs_lead_active_db']['median_db']:+5.2f}dB | "
                f"monoΔ={m['guitar_stereo']['mono_minus_stereo_db']:+5.2f}dB lr={m['guitar_stereo']['lr_corr']:.2f} | "
                f"jmp99={m['guitar_level_jumps']['p99_jump_db']:4.1f}dB crest={m['guitar_crest_db']:4.1f}dB "
                f"mod={m['guitar_active_p90_p10_db']:4.1f}dB clip={m['raw_clipped_samples']}"
            )
        ar = articulation_results[tag]
        print(f"--- {tag} (MIDI ARTICULATION, fixed T1 renderer) ---")
        print("  Invariants:", ar["invariants"])
        p0m, p1m = ar["P0_legacy_midi"], ar["P1_articulated_v1_midi"]
        print(f"  P0 legacy:        mute/open_dur={p0m['mute_to_open_dur_ratio']} open-mute_vel={p0m['open_minus_mute_vel']} "
              f"mute_16={p0m['by_attack_kind']['mute']['mean_dur_16ths']} open_16={p0m['by_attack_kind']['open']['mean_dur_16ths']} "
              f"sus_16={p0m['by_attack_kind']['sustain']['mean_dur_16ths']} pe_16={p0m['by_attack_kind']['phrase_end']['mean_dur_16ths']} "
              f"| mod={ar['audio_on_fixed_T1_dist2_mono']['P0_legacy']['guitar_active_p90_p10_db']}dB crest={ar['audio_on_fixed_T1_dist2_mono']['P0_legacy']['guitar_crest_db']}dB")
        print(f"  P1 articulated_v1: mute/open_dur={p1m['mute_to_open_dur_ratio']} open-mute_vel={p1m['open_minus_mute_vel']} "
              f"mute_16={p1m['by_attack_kind']['mute']['mean_dur_16ths']} open_16={p1m['by_attack_kind']['open']['mean_dur_16ths']} "
              f"sus_16={p1m['by_attack_kind']['sustain']['mean_dur_16ths']} pe_16={p1m['by_attack_kind']['phrase_end']['mean_dur_16ths']} "
              f"| mod={ar['audio_on_fixed_T1_dist2_mono']['P1_articulated_v1']['guitar_active_p90_p10_db']}dB crest={ar['audio_on_fixed_T1_dist2_mono']['P1_articulated_v1']['guitar_crest_db']}dB")
        cm = combined_results[tag]["P1_T3_metrics"]
        print(f"  P1 + T3 combined: voc300-3k={cm['guitar_spectral_bands']['vocal_core_300_3000hz']:.3f} g/l={cm['guitar_vs_lead_active_db']['median_db']:+5.2f}dB "
              f"monoΔ={cm['guitar_stereo']['mono_minus_stereo_db']:+5.2f}dB jmp99={cm['guitar_level_jumps']['p99_jump_db']:4.1f}dB "
              f"crest={cm['guitar_crest_db']:4.1f}dB mod={cm['guitar_active_p90_p10_db']:4.1f}dB clip={cm['raw_clipped_samples']}")

    print("\n--- FULL-SONG SOLO INVARIANCE CHECKS ---")
    print(json.dumps(full_song_solo_checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
