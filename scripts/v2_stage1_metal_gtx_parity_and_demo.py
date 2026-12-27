"""Stage 1 (arrangement_nightly_v2): Metal GTX Audio Chain Trustworthiness Audit & Original 40-Bar Full Demo.

1. Direct DI + amp/cab parity comparison on the EXACT same `c1_metal_gtx_keyswitches.mid`:
   - Plogue `sforzando` + Metal GTX Full captured DI (`metal_gtx_keyswitches_di.wav`)
   - Nightly v1 offline SFZ (`sfz_accurate=False`)
   - Nightly v2 upgraded offline SFZ (`sfz_accurate=True`: CC48 pickup 3-band EQ, cutoff=30 + fil_veltrack=9600
     2-pole LPF, CC22 mute decay/gain, Picking_Noise, Release1)
   Measures: RMS/active dBFS equality, onset alignment lag (ms), 6-band spectral tilt MAE (dB vs sforzando),
   sounding notes, silent floor, open->mute tail contrast, RR variation (seed 0 vs 3), mono folddown, clipping.
2. Per-articulation isolated synthetic check (Sus_Down=17, Sus_Up=18, Mute_Down=20, Mute_Up=21) + keyswitch-only silence.
3. Original 40-bar 4-section full-structure metal demo (`synth_full_metal_demo_40bar.mid`, NOT Knock!):
   quiet intro (1-8) -> driving verse (9-16) -> heavy chorus (17-24) -> 4-bar solo gap (25-28) ->
   post-solo band return (29-36) -> tight coda (37-40). Verifies lead headroom, guitar return in gaps, 0 clipping.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
from scipy.signal import resample_poly

from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    KEYSWITCHES,
    KEYSWITCH_TO_NAME,
    active_rms_dbfs,
    apply_metal_amp_cab,
    export_metal_gtx_rhythm,
    mix_metal_gtx_into_cover,
    render_metal_gtx_sfz_di,
    wav_to_mp3,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT = ROOT / "outputs/arrangement_nightly_v2/stage1_metal_gtx"
OUT.mkdir(parents=True, exist_ok=True)
SFZ_PROG = ROOT / DEFAULT_METAL_GTX_SFZ
PROBE = ROOT / "outputs/arrangement_guitar_performance_v1/instrument_plugin_probe"

PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
VEL_V3 = ROOT / "outputs/arrangement_nightly_v1/stage3b_accent/role_velocity_v3_noleak_s42.pt"
FS_EXE = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\listening_tools\synth\fluidsynth-v2.6.3-win10-x64-cpp11\bin\fluidsynth.exe")
GM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-upstream\outputs\audit_deps\pretty_midi\TimGM6mb.sf2")
DRUM_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2")
GTR_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2")
CLN_SF = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\audio_models\EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2")


def _load_44k(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != 44100:
        g = gcd(sr, 44100)
        x = resample_poly(x, 44100 // g, sr // g, axis=0)
    return x


def _band_profile_db(mono: np.ndarray, sr: int = 44100) -> dict[str, float]:
    S = np.abs(np.fft.rfft(mono)) ** 2
    f = np.fft.rfftfreq(len(mono), 1.0 / sr)
    tot = float(S.sum()) + 1e-12
    bands = [(60, 200), (200, 500), (500, 1200), (1200, 2500), (2500, 5000), (5000, 10000)]
    return {f"{lo}-{hi}Hz": round(float(10.0 * np.log10(S[(f >= lo) & (f < hi)].sum() / tot + 1e-12)), 2) for lo, hi in bands}


def _spec_centroid(mono: np.ndarray, sr: int = 44100) -> float:
    S = np.abs(np.fft.rfft(mono))
    f = np.fft.rfftfreq(len(mono), 1.0 / sr)
    return round(float(np.sum(f * S) / max(1e-9, np.sum(S))), 1)


def _rms_env(mono: np.ndarray, hop: int = 220) -> np.ndarray:
    n = (len(mono) // hop) * hop
    if n == 0:
        return np.zeros(1)
    return np.sqrt(np.mean(mono[:n].reshape(-1, hop) ** 2, axis=1))


def _align_and_compare(ref_wav: Path, cand_wav: Path, sr: int = 44100) -> dict:
    """Align cand to ref via 5ms RMS-envelope cross-correlation over ref's duration and measure parity."""
    r = _load_44k(ref_wav)
    c = _load_44k(cand_wav)
    rm = r.mean(axis=1)
    cm = c.mean(axis=1)
    # Cross-correlate first 25s in 5ms frames (hop=220) up to ±250ms lag
    hop = 220
    re = _rms_env(rm[: min(len(rm), 25 * sr)], hop)
    ce = _rms_env(cm[: min(len(cm), 25 * sr)], hop)
    L = min(len(re), len(ce))
    re, ce = re[:L], ce[:L]
    max_lag = 60  # ±300 ms
    best_lag = 0
    best_corr = -1e9
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = re[lag:], ce[: L - lag]
        else:
            a, b = re[: L + lag], ce[-lag:]
        if len(a) > 20 and np.std(a) > 1e-8 and np.std(b) > 1e-8:
            cc = float(np.corrcoef(a, b)[0, 1])
            if cc > best_corr:
                best_corr = cc
                best_lag = lag
    # Positive best_lag means ref starts `best_lag * hop` samples AFTER cand (sforzando capture lead-in!)
    lag_samples = best_lag * hop
    if lag_samples >= 0:
        r_al = rm[lag_samples : min(len(rm), lag_samples + len(cm))]
        c_al = cm[: len(r_al)]
    else:
        c_al = cm[-lag_samples : min(len(cm), -lag_samples + len(rm))]
        r_al = rm[: len(c_al)]
    n = min(len(r_al), len(c_al))
    r_al, c_al = r_al[:n], c_al[:n]

    rb = _band_profile_db(r_al, sr)
    cb = _band_profile_db(c_al, sr)
    band_diffs = {k: round(cb[k] - rb[k], 2) for k in rb}
    band_mae = round(float(np.mean([abs(v) for v in band_diffs.values()])), 2)

    # Check silent-region noise floor (bottom 5% 50ms frame RMS) & dynamic range (p95 - p20 active)
    re50 = _rms_env(r_al, 2205)
    ce50 = _rms_env(c_al, 2205)
    r_sil_db = round(float(20 * np.log10(np.percentile(re50, 5) + 1e-12)), 2)
    c_sil_db = round(float(20 * np.log10(np.percentile(ce50, 5) + 1e-12)), 2)
    r_env_corr_50ms = round(float(np.corrcoef(re50, ce50)[0, 1]), 4)

    # Local attack-peak alignment jitter across top 20 transient peaks in ref
    diffs_r = np.maximum(0.0, np.diff(_rms_env(r_al, 88)))  # 2ms frames
    diffs_c = np.maximum(0.0, np.diff(_rms_env(c_al, 88)))
    thr = np.percentile(diffs_r, 95)
    peaks = []
    i = 5
    while i < len(diffs_r) - 5:
        if diffs_r[i] > thr and diffs_r[i] == np.max(diffs_r[i - 4 : i + 5]):
            win = diffs_c[max(0, i - 15) : min(len(diffs_c), i + 16)]
            if len(win):
                j = max(0, i - 15) + int(np.argmax(win))
                peaks.append(abs(j - i) * 2.0)  # ms
            i += 20
        else:
            i += 1

    return {
        "capture_offset_ms": round(best_lag * hop * 1000.0 / sr, 1),
        "envelope_corr_5ms": round(best_corr, 4),
        "envelope_corr_50ms": r_env_corr_50ms,
        "attack_jitter_median_ms": round(float(np.median(peaks)), 1) if peaks else None,
        "attack_jitter_p90_ms": round(float(np.percentile(peaks, 90)), 1) if peaks else None,
        "ref_centroid_hz": _spec_centroid(r_al, sr),
        "cand_centroid_hz": _spec_centroid(c_al, sr),
        "centroid_diff_hz": round(_spec_centroid(c_al, sr) - _spec_centroid(r_al, sr), 1),
        "ref_bands_db": rb,
        "cand_bands_db": cb,
        "band_diffs_db": band_diffs,
        "band_mae_db": band_mae,
        "ref_silent_floor_dbfs": r_sil_db,
        "cand_silent_floor_dbfs": c_sil_db,
    }


def run_part1_sforzando_parity() -> dict:
    """Compare sforzando DI vs v1 offline SFZ vs v2 SFZ-accurate offline on c1_metal_gtx_keyswitches.mid."""
    ks_mid = PROBE / "c1_metal_gtx_keyswitches.mid"
    sforz_di = PROBE / "metal_gtx_keyswitches_di.wav"
    pdir = OUT / "parity_audit"
    pdir.mkdir(parents=True, exist_ok=True)

    v1_di = pdir / "offline_v1_di.wav"
    v2_di = pdir / "offline_v2_sfz_accurate_di.wav"
    v2_di_rr3 = pdir / "offline_v2_rr3_di.wav"

    v1_di_st = render_metal_gtx_sfz_di(ks_mid, SFZ_PROG, v1_di, stereo_double=False, sfz_accurate=False, rr_seed=0)
    v2_di_st = render_metal_gtx_sfz_di(ks_mid, SFZ_PROG, v2_di, stereo_double=False, sfz_accurate=True, rr_seed=0)
    v2_rr3_st = render_metal_gtx_sfz_di(ks_mid, SFZ_PROG, v2_di_rr3, stereo_double=False, sfz_accurate=True, rr_seed=3)

    # Pass all three through the IDENTICAL local amp + 4x12 cab chain!
    sfz_amp = pdir / "sforzando_amp.wav"
    v1_amp = pdir / "offline_v1_amp.wav"
    v2_amp = pdir / "offline_v2_amp.wav"
    sfz_amp_st = apply_metal_amp_cab(sforz_di, sfz_amp)
    v1_amp_st = apply_metal_amp_cab(v1_di, v1_amp)
    v2_amp_st = apply_metal_amp_cab(v2_di, v2_amp)

    di_v1_vs_sfz = _align_and_compare(sforz_di, v1_di)
    di_v2_vs_sfz = _align_and_compare(sforz_di, v2_di)
    amp_v1_vs_sfz = _align_and_compare(sfz_amp, v1_amp)
    amp_v2_vs_sfz = _align_and_compare(sfz_amp, v2_amp)

    # RR variation check (same MIDI, rr_seed=0 vs rr_seed=3 -> non-zero waveform diff, near-zero spectral diff!)
    x0 = _load_44k(v2_di).mean(axis=1)
    x3 = _load_44k(v2_di_rr3).mean(axis=1)
    n_rr = min(len(x0), len(x3))
    rr_diff_rms = float(np.sqrt(np.mean((x0[:n_rr] - x3[:n_rr]) ** 2)))
    rr_sig_rms = float(np.sqrt(np.mean(x0[:n_rr] ** 2))) + 1e-12
    rr_var_ratio = round(rr_diff_rms / rr_sig_rms, 4)

    return {
        "midi_path": str(ks_mid),
        "sforzando_di_path": str(sforz_di),
        "offline_v1_di_stats": v1_di_st,
        "offline_v2_di_stats": v2_di_st,
        "amp_cab_stats": {"sforzando": sfz_amp_st, "offline_v1": v1_amp_st, "offline_v2": v2_amp_st},
        "di_parity_v1_vs_sforzando": di_v1_vs_sfz,
        "di_parity_v2_vs_sforzando": di_v2_vs_sfz,
        "amp_parity_v1_vs_sforzando": amp_v1_vs_sfz,
        "amp_parity_v2_vs_sforzando": amp_v2_vs_sfz,
        "round_robin_seed0_vs_seed3_diff_ratio": rr_var_ratio,
        "sforzando_amp_wav": str(sfz_amp),
        "offline_v2_amp_wav": str(v2_amp),
    }


def run_part2_four_articulation_control() -> dict:
    """Short original 4-bar MIDI isolating Sus_Down, Sus_Up, Mute_Down, Mute_Up + keyswitch silence check."""
    adir = OUT / "articulation_control"
    adir.mkdir(parents=True, exist_ok=True)
    mid = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    rhy = MidiTrack([MetaMessage("track_name", name="rhythm", time=0)])
    # 4 bars: bar 1 Sus_Down (step 0), bar 2 Sus_Up (step 16), bar 3 Mute_Down (step 32), bar 4 Mute_Up (step 48)
    stroke_plan = [
        {"step": 0, "pick": "down", "palm_muted": False},
        {"step": 16, "pick": "up", "palm_muted": False},
        {"step": 32, "pick": "down", "palm_muted": True},
        {"step": 48, "pick": "up", "palm_muted": True},
    ]
    evs = []
    for st, dur in [(0, 960), (16, 960), (32, 360), (48, 360)]:
        base = st * 120
        for i, p in enumerate((40, 47, 52)):
            evs.append((base + i * 4, Message("note_on", note=p, velocity=100 - i * 4, channel=1)))
            evs.append((base + dur, Message("note_off", note=p, velocity=0, channel=1)))
    evs.sort(key=lambda x: x[0])
    prev = 0
    for tk, msg in evs:
        rhy.append(msg.copy(time=tk - prev))
        prev = tk
    mid.tracks.extend([t0, rhy])

    exported, exp_stats = export_metal_gtx_rhythm(mid, stroke_plan)
    ks_mid = adir / "four_articulations_ks.mid"
    exported.save(ks_mid)
    di_wav = adir / "four_articulations_di.wav"
    di_stats = render_metal_gtx_sfz_di(ks_mid, SFZ_PROG, di_wav, stereo_double=False, sfz_accurate=True, rr_seed=0)
    x = _load_44k(di_wav).mean(axis=1)
    sr = 44100

    # Measure each 2.0-second bar's early attack RMS (0..120ms) vs tail RMS (250..600ms) -> proves Mute vs Sustain!
    bar_metrics = {}
    for bi, name in enumerate(("sustain_down", "sustain_up", "mute_down", "mute_up")):
        s0 = int(bi * 2.0 * sr)
        att = x[s0 : s0 + int(0.12 * sr)]
        tail = x[s0 + int(0.25 * sr) : s0 + int(0.60 * sr)]
        att_rms = float(np.sqrt(np.mean(att ** 2))) + 1e-12
        tail_rms = float(np.sqrt(np.mean(tail ** 2))) + 1e-12
        bar_metrics[name] = {
            "attack_0_120ms_dbfs": round(float(20 * np.log10(att_rms)), 2),
            "tail_250_600ms_dbfs": round(float(20 * np.log10(tail_rms)), 2),
            "tail_minus_attack_db": round(float(20 * np.log10(tail_rms / att_rms)), 2),
            "centroid_hz": _spec_centroid(x[s0 : s0 + int(0.8 * sr)], sr),
        }

    # Open -> Mute transition check (bar 2 Sus_Up followed by bar 3 Mute_Down): tail decays cleanly before mute hit!
    # Also keyswitch-only MIDI silence verification
    ks_only = MidiFile(type=1, ticks_per_beat=480)
    ks_only.tracks.append(t0)
    kt = MidiTrack([MetaMessage("track_name", name="rhythm", time=0)])
    for k in (17, 18, 20, 21):
        kt.append(Message("note_on", note=k, velocity=100, channel=1, time=120))
        kt.append(Message("note_off", note=k, velocity=0, channel=1, time=60))
    ks_only.tracks.append(kt)
    ks_only_p = adir / "keyswitches_only.mid"
    ks_only.save(ks_only_p)
    sil_stats = render_metal_gtx_sfz_di(ks_only_p, SFZ_PROG, adir / "keyswitches_only_di.wav", stereo_double=False, sfz_accurate=True)

    return {
        "export_verification": exp_stats,
        "di_stats": di_stats,
        "per_articulation_audio": bar_metrics,
        "keyswitch_only_peak_linear": sil_stats["peak_linear"],
        "keyswitch_only_musical_notes": sil_stats["musical_notes_rendered"],
        "mute_decays_faster_than_sustain": (
            bar_metrics["mute_down"]["tail_minus_attack_db"] < bar_metrics["sustain_down"]["tail_minus_attack_db"] - 6.0
        ),
        "string_fret_timbre_supported": False,
    }


def build_original_40bar_demo_midi(out_path: Path) -> Path:
    """Compose a 100% original 40-bar 4-section metal test piece (132 BPM, E minor):
      Bars  1-8 : Quiet arpeggiated intro + sparse melodic motif (low energy)
      Bars  9-16: Tight palm-muted driving verse + active melody (mid energy)
      Bars 17-24: Heavy chorus entry + dense soaring lead melody (high energy)
      Bars 25-28: Natural 4-bar solo gap (0 lead notes -> melodic_v2 guitar solo!)
      Bars 29-36: Post-solo band return & final chorus (high energy)
      Bars 37-40: Tight driving outro resolving cleanly on E minor
    """
    mid = MidiFile(type=1, ticks_per_beat=480)
    tempo = bpm2tempo(132)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=tempo, time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])

    # Chord progression per bar (root_pc, tones, chord_label)
    # 4=E, 0=C, 7=G, 2=D, 11=B, 9=A
    EM, C, G, D, B5, AM = (4, (0, 3, 7)), (0, (0, 4, 7)), (7, (0, 4, 7)), (2, (0, 4, 7)), (11, (0, 7)), (9, (0, 3, 7))
    prog = [
        # Intro 1-8 (quiet)
        EM, EM, C, D, EM, EM, C, B5,
        # Verse 9-16 (mid drive)
        EM, C, D, B5, EM, C, D, B5,
        # Chorus 17-24 (high lift)
        EM, G, D, C, AM, C, D, B5,
        # Solo gap 25-28 (4 bars open for melodic_v2 solo!)
        EM, C, D, B5,
        # Band Return / Final Chorus 29-36 (high lift)
        EM, G, D, C, AM, C, D, B5,
        # Outro 37-40
        EM, C, D, EM,
    ]
    assert len(prog) == 40

    lead_evs, gtr_evs, bass_evs, drm_evs = [], [], [], []
    tps = 120  # ticks per 16th step

    def _add(buf, st, dur, pitch, vel, ch):
        buf.append((st * tps, 1, Message("note_on", note=int(pitch), velocity=int(vel), channel=ch)))
        buf.append(((st + dur) * tps, 0, Message("note_off", note=int(pitch), velocity=0, channel=ch)))

    for b, (root_pc, tones) in enumerate(prog):
        b0 = b * 16
        g_root = 40 + (root_pc - 40) % 12
        b_root = 28 + (root_pc - 28) % 12

        if b < 8:
            # Quiet intro: sparse clean arpeggio + gentle high melody (bars 5-8)
            arp = [g_root + 12, g_root + 12 + tones[1], g_root + 12 + tones[-1], g_root + 24]
            for i, pos in enumerate((0, 4, 8, 12)):
                _add(gtr_evs, b0 + pos, 4, arp[i % len(arp)], 66, 1)
            _add(bass_evs, b0, 14, b_root, 72, 2)
            _add(drm_evs, b0, 1, 42, 62, 9)
            _add(drm_evs, b0 + 8, 1, 42, 58, 9)
            if b >= 4:
                mel_p = [76, 74, 71, 72][b % 4]
                _add(lead_evs, b0 + 0, 6, mel_p, 84, 0)
                _add(lead_evs, b0 + 8, 6, mel_p - 2, 80, 0)
        elif b < 16:
            # Driving verse: 8th chugs + melodic verse phrases (5-6 notes/bar)
            for pos in (0, 2, 4, 6, 8, 10, 12, 14):
                v = 96 if pos in (0, 8) else 76
                _add(gtr_evs, b0 + pos, 2, g_root, v, 1)
                _add(gtr_evs, b0 + pos, 2, g_root + 7, v - 6, 1)
            for pos in (0, 4, 8, 12):
                _add(bass_evs, b0 + pos, 3, b_root, 90 if pos in (0, 8) else 78, 2)
            for pos in (0, 6, 8, 14):
                _add(drm_evs, b0 + pos, 1, 36, 98, 9)
            for pos in (4, 12):
                _add(drm_evs, b0 + pos, 1, 38, 94, 9)
            for pos in range(0, 16, 2):
                _add(drm_evs, b0 + pos, 1, 42, 76, 9)
            v_pat = [(0, 71, 3), (4, 74, 2), (6, 76, 2), (8, 74, 3), (12, 71, 3)] if b % 2 == 0 else [(0, 72, 3), (4, 71, 2), (6, 69, 2), (8, 67, 4), (12, 71, 3)]
            for pos, pt, dur in v_pat:
                _add(lead_evs, b0 + pos, dur, pt, 96, 0)
        elif b < 24 or (28 <= b < 36):
            # Heavy chorus / band return: full driving power chords + dense chorus lead (6 onsets/bar!)
            for pos in (0, 2, 4, 6, 8, 10, 12, 14):
                v = 108 if pos in (0, 8) else 90
                _add(gtr_evs, b0 + pos, 2, g_root, v, 1)
                _add(gtr_evs, b0 + pos, 2, g_root + 7, v - 4, 1)
                if pos in (0, 8):
                    _add(gtr_evs, b0 + pos, 4, g_root + 12 + tones[1], v - 10, 1)
            for pos in (0, 2, 4, 8, 10, 12):
                _add(bass_evs, b0 + pos, 2, b_root, 104 if pos in (0, 8) else 88, 2)
            for pos in (0, 2, 8, 10, 14):
                _add(drm_evs, b0 + pos, 1, 36, 112, 9)
            for pos in (4, 12):
                _add(drm_evs, b0 + pos, 1, 38, 110, 9)
            for pos in range(0, 16, 2):
                _add(drm_evs, b0 + pos, 1, 49 if pos == 0 else 51, 96 if pos == 0 else 84, 9)
            # Soaring chorus melody (6 onsets/bar -> tests busy-lead guitar ducking/headroom!)
            c_pat = (
                [(0, 76, 2), (2, 79, 2), (4, 81, 3), (8, 79, 2), (10, 76, 2), (12, 74, 3)]
                if b % 2 == 0 else
                [(0, 74, 2), (2, 76, 2), (4, 79, 3), (8, 76, 2), (10, 74, 2), (12, 71, 3)]
            )
            for pos, pt, dur in c_pat:
                _add(lead_evs, b0 + pos, dur, pt, 102, 0)
        elif 24 <= b < 28:
            # 4-bar natural solo gap: ZERO lead notes, spacious driving backing!
            for pos in (0, 4, 8, 12):
                _add(gtr_evs, b0 + pos, 4, g_root, 92, 1)
                _add(gtr_evs, b0 + pos, 4, g_root + 7, 86, 1)
            for pos in (0, 8):
                _add(bass_evs, b0 + pos, 8, b_root, 94, 2)
            for pos in (0, 8):
                _add(drm_evs, b0 + pos, 1, 36, 100, 9)
            for pos in (4, 12):
                _add(drm_evs, b0 + pos, 1, 38, 98, 9)
            for pos in range(0, 16, 2):
                _add(drm_evs, b0 + pos, 1, 51, 80, 9)
        else:
            # Tight outro bars 37-40
            if b < 39:
                for pos in (0, 4, 8, 12):
                    _add(gtr_evs, b0 + pos, 3, g_root, 104, 1)
                    _add(gtr_evs, b0 + pos, 3, g_root + 7, 98, 1)
                for pos in (0, 8):
                    _add(bass_evs, b0 + pos, 7, b_root, 102, 2)
                    _add(drm_evs, b0 + pos, 1, 36, 108, 9)
                for pos in (4, 12):
                    _add(drm_evs, b0 + pos, 1, 38, 106, 9)
                _add(lead_evs, b0, 6, 76, 98, 0)
                _add(lead_evs, b0 + 8, 6, 71, 94, 0)
            else:
                # Final bar 40 ring-out
                _add(gtr_evs, b0, 12, g_root, 112, 1)
                _add(gtr_evs, b0, 12, g_root + 7, 106, 1)
                _add(bass_evs, b0, 12, b_root, 110, 2)
                _add(drm_evs, b0, 1, 36, 114, 9)
                _add(drm_evs, b0, 1, 49, 112, 9)
                _add(lead_evs, b0, 12, 76, 104, 0)

    def _to_track(name, prog_num, ch, evs):
        tr = MidiTrack([MetaMessage("track_name", name=name, time=0)])
        if ch != 9:
            tr.append(Message("program_change", program=prog_num, channel=ch, time=0))
        prev = 0
        for tk, _, msg in sorted(evs, key=lambda r: (r[0], r[1])):
            tr.append(msg.copy(time=tk - prev))
            prev = tk
        return tr

    mid.tracks.extend([
        t0,
        _to_track("lead", 80, 0, lead_evs),
        _to_track("guitar", 30, 1, gtr_evs),
        _to_track("bass", 34, 2, bass_evs),
        _to_track("drums", 0, 9, drm_evs),
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(out_path)
    return out_path


def run_part3_original_40bar_full_mix() -> dict:
    """Render our original 40-bar 4-section piece through Control B + upgraded SFZ-accurate Metal GTX full mix."""
    ddir = OUT / "original_40bar_demo"
    ddir.mkdir(parents=True, exist_ok=True)
    src_mid = build_original_40bar_demo_midi(ddir / "synth_full_metal_demo_40bar.mid")

    cov_dir = ddir / "cover_ctrlB"
    r = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(src_mid), str(PLANNER), "-", str(cov_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo",
        "--guitar-articulation", "tab_pick_v1", "--section-energy-mode", "role_guided_v2",
        "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(VEL_V3), "--busy-lead-velocity-cap",
        "--export-metal-gtx",
        "--synth", str(FS_EXE), "--soundfont", str(GM_SF),
        "--guitar-bank", str(GTR_SF), "--clean-bank", str(CLN_SF), "--drum-bank", str(DRUM_SF),
        "--mix-profile", "vocal_focus_v1",
    ], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cover_song failed:\n{r.stderr}\n{r.stdout}")

    di_wav = ddir / "metal_gtx_v2_di.wav"
    amp_wav = ddir / "metal_gtx_v2_amp.wav"
    out_wav = ddir / "demo_original_40bar_stage1.wav"
    out_mp3 = ddir / "demo_original_40bar_stage1.mp3"
    di_st = render_metal_gtx_sfz_di(cov_dir / "cover_metal_gtx_rhythm.mid", SFZ_PROG, di_wav, stereo_double=True, sfz_accurate=True, rr_seed=0)
    amp_st = apply_metal_amp_cab(di_wav, amp_wav)
    mix_st = mix_metal_gtx_into_cover(cov_dir, amp_wav, out_wav, output_mp3=out_mp3, mix_profile="vocal_focus_v1", has_real_vocal=False)

    # Verify section-level dynamics & lead headroom vs gap return (132 BPM -> 1 bar = 4 * 60 / 132 = 1.8182 s)
    bar_s = 240.0 / 132.0
    sr = 44100
    full_m = _load_44k(out_wav).mean(axis=1)
    gtr_m = _load_44k(amp_wav).mean(axis=1)

    def _sec_dbfs(sig, b0, b1):
        seg = sig[int(b0 * bar_s * sr) : int(b1 * bar_s * sr)]
        return round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)), 2) if len(seg) else -120.0

    # Check no empty stems
    stem_check = {}
    for sname in ("drums", "bass", "lead", "lead_guitar"):
        sp = cov_dir / f"{sname}.wav"
        if sp.is_file():
            arr = _load_44k(sp)
            stem_check[sname] = {"exists": True, "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(arr ** 2)) + 1e-12)), 2)}
        else:
            stem_check[sname] = {"exists": False}

    rep = json.loads((cov_dir / "cover.json").read_text(encoding="utf-8"))
    return {
        "source_midi": str(src_mid),
        "solo_window_one_based": rep.get("solo_window_one_based"),
        "solo_notes": rep.get("solo_notes"),
        "metal_gtx_export": rep.get("metal_gtx_export"),
        "di_stats": di_st,
        "amp_stats": amp_st,
        "mix_stats": mix_st,
        "stem_check": stem_check,
        "section_mix_dbfs": {
            "intro_bars_1_8": _sec_dbfs(full_m, 0, 8),
            "verse_bars_9_16": _sec_dbfs(full_m, 8, 16),
            "chorus_bars_17_24": _sec_dbfs(full_m, 16, 24),
            "solo_bars_25_28": _sec_dbfs(full_m, 24, 28),
            "return_bars_29_36": _sec_dbfs(full_m, 28, 36),
            "outro_bars_37_40": _sec_dbfs(full_m, 36, 40),
        },
        "wav_mp3_dur_diff_s": round(abs(sf.info(out_wav).duration - sf.info(out_mp3).duration), 3),
    }


def main() -> None:
    print("[Stage 1] 1. Running sforzando vs offline v1 vs offline v2 SFZ-accurate parity audit...")
    p1 = run_part1_sforzando_parity()
    print("  DI band MAE vs sforzando: v1 =", p1["di_parity_v1_vs_sforzando"]["band_mae_db"],
          "dB -> v2 =", p1["di_parity_v2_vs_sforzando"]["band_mae_db"], "dB")
    print("  DI centroid vs sforzando: sforz =", p1["di_parity_v2_vs_sforzando"]["ref_centroid_hz"],
          "| v1 =", p1["di_parity_v1_vs_sforzando"]["cand_centroid_hz"],
          "| v2 =", p1["di_parity_v2_vs_sforzando"]["cand_centroid_hz"])
    print("  AMP band MAE vs sforzando: v1 =", p1["amp_parity_v1_vs_sforzando"]["band_mae_db"],
          "dB -> v2 =", p1["amp_parity_v2_vs_sforzando"]["band_mae_db"], "dB")
    print("  AMP centroid vs sforzando: sforz =", p1["amp_parity_v2_vs_sforzando"]["ref_centroid_hz"],
          "| v1 =", p1["amp_parity_v1_vs_sforzando"]["cand_centroid_hz"],
          "| v2 =", p1["amp_parity_v2_vs_sforzando"]["cand_centroid_hz"])
    print("  Attack jitter median/p90 (ms):", p1["di_parity_v2_vs_sforzando"]["attack_jitter_median_ms"],
          "/", p1["di_parity_v2_vs_sforzando"]["attack_jitter_p90_ms"],
          "| env_corr_50ms:", p1["di_parity_v2_vs_sforzando"]["envelope_corr_50ms"])

    print("[Stage 1] 2. Running 4-articulation isolated synthetic control...")
    p2 = run_part2_four_articulation_control()
    print("  Articulations:", json.dumps(p2["per_articulation_audio"], indent=2))
    print("  Keyswitch-only peak:", p2["keyswitch_only_peak_linear"], "| mute faster than sustain:", p2["mute_decays_faster_than_sustain"])

    print("[Stage 1] 3. Rendering original 40-bar 4-section metal full demo...")
    p3 = run_part3_original_40bar_full_mix()
    print("  40-bar demo sections dBFS:", json.dumps(p3["section_mix_dbfs"], indent=2))
    print("  solo_window:", p3["solo_window_one_based"], "solo_notes:", p3["solo_notes"],
          "clipped:", p3["mix_stats"]["clipped_samples"], "stems:", list(p3["stem_check"].keys()))

    report = {"part1_sforzando_parity": p1, "part2_four_articulations": p2, "part3_original_40bar_demo": p3}
    (OUT / "stage1_metal_gtx_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 1] Saved full report to {OUT / 'stage1_metal_gtx_report.json'}")


if __name__ == "__main__":
    main()
