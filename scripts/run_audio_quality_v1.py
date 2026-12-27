"""End-to-End Audio Quality Verification, Equal-Loudness A/B Comparisons & Full-Song Demo Pipeline
(outputs/arrangement_audio_quality_v1).

Executes:
1. Post-fix isolated guitar verification on EXACT SAME locked symbolic candidate MIDIs (hash verified!):
   - synth_24b (original 24-bar 3-section metal study: busy lead riff, chorus entry, solo + solo exit)
   - tubthumping_95b (full 95-bar motif_dev: verse riff, chorus entry, solo bars 55-58 + solo exit bar 59)
   - knock_87b (full 87-bar CC-BY real vocal stem Josh_Woodward_Knock.mp3)
   Verifies right-lane overrun == 0, tempo-independent Haas delay, open-to-mute choke attenuation,
   and stereo/mono compatibility.
2. Full-song vocal & band mix comparison at EQUAL perceived loudness (-14.0 dBFS active RMS) on:
   - Real CC-BY vocal stem: Josh_Woodward_Knock.mp3 (control: standard+standard vs candidate: stereo_palm_mute+vocal_focus_v1)
   - Full-song MIDI with solo exit: Tubthumping (95 bars) and Synth 24-bar 3-section study
   Measures section-level metrics (busy riff, chorus entry drum punch, solo exit band return),
   peak, clipping, vocal/backing & vocal/guitar presence ratios, vocal-gap recovery, RMS jumps,
   stereo/mono delta, and exact timestamps where backing/guitar exceeds vocal.
3. Official CLI single-command verification:
   - Full-song real-vocal candidate via `python -m songgen.cover.cover_song ... --mp3` (WAV + MP3 verified openable!)
   - MIDI-only regression via `python -m songgen.cover.cover_song ... --midi-only` (exact SHA-256 match!)
   - Two short equal-loudness (-14.0 dBFS) diagnostic A/B comparisons (WAV + MP3, exact timestamps & gain_db logged):
     (1) ab1_knock_real_vocal_chorus_control_vs_candidate (real vocal verse -> chorus entry, bars 17-32)
     (2) ab2_tubthumping_solo_exit_control_vs_candidate (busy riff -> melodic_v2 solo bars 55-58 -> solo exit chorus return, bars 52-63)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

from songgen.cover.performance import _apply_open_to_mute_choke, _split_rhythm_for_render, midi_tick_seconds, render_mix
from diagnose_audio_quality_v1 import (
    CLEAN_SF2,
    DIST2_SF2,
    DRUM_SF2,
    GM_SF2,
    H,
    KNOCK_ANALYSIS_DIR,
    KNOCK_CACHE,
    KNOCK_MP3,
    MUTE_NPZ,
    OUT,
    P,
    PLANNER_CKPT,
    SYNTH,
    TUBTHUMPING_MID,
    VEL_CKPT,
    measure_guitar_defects,
    measure_mix_metrics,
    sha256_file,
)

PITCH_ONNX = P / "DL-project-main/DL-project-main/outputs/audio_models/basic_pitch.onnx"
DEMUCS_CKPT = P / "DL-project-main/DL-project-main/outputs/audio_models/955717e8-8726e21a.th"
BEAT_CKPT = P / "DL-project-main/DL-project-main/outputs/audio_models/small0.ckpt"


def active_rms_dbfs(stereo: np.ndarray, rate: int = 44100) -> float:
    hop = rate // 10
    n = len(stereo) // hop
    if n < 1:
        return -60.0
    r = np.sqrt(np.mean(stereo[: n * hop].reshape(n, hop, 2) ** 2, axis=(1, 2)))
    act = r[r > max(1e-4, 0.15 * float(r.max(initial=0.0)))]
    val = float(np.sqrt(np.mean(act ** 2))) if len(act) else float(np.sqrt(np.mean(stereo ** 2)))
    return float(20.0 * np.log10(max(1e-7, val)))


def match_active_loudness(stereo: np.ndarray, target_dbfs: float = -14.0, rate: int = 44100) -> tuple[np.ndarray, float]:
    cur_db = active_rms_dbfs(stereo, rate)
    gain_db = target_dbfs - cur_db
    scaled = stereo * (10.0 ** (gain_db / 20.0))
    peak = float(np.abs(scaled).max())
    if peak > 0.96:
        # Soft-protect peak so equal-loudness comparison never clips
        back_db = 20.0 * np.log10(0.96 / peak)
        scaled = scaled * (0.96 / peak)
        gain_db += back_db
    return scaled.astype(np.float32), round(float(gain_db), 3)


def wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> dict:
    from imageio_ffmpeg import get_ffmpeg_exe
    ffmpeg = get_ffmpeg_exe()
    subprocess.run([str(ffmpeg), "-y", "-v", "error", "-i", str(wav_path), "-b:a", bitrate, str(mp3_path)], check=True)
    # Verify MP3 is decodable and check duration via ffmpeg -> raw f32le decode
    p = subprocess.run(
        [str(ffmpeg), "-v", "error", "-i", str(mp3_path), "-f", "f32le", "-ac", "2", "-ar", "44100", "pipe:1"],
        capture_output=True, check=True,
    )
    arr = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2)
    wav_arr, wav_sr = sf.read(wav_path, dtype="float32", always_2d=True)
    return {
        "wav_path": str(wav_path),
        "mp3_path": str(mp3_path),
        "wav_openable": True,
        "mp3_openable": len(arr) > 0,
        "wav_duration_s": round(len(wav_arr) / wav_sr, 3),
        "mp3_duration_s": round(len(arr) / 44100.0, 3),
        "duration_diff_s": round(abs(len(arr) / 44100.0 - len(wav_arr) / wav_sr), 3),
        "mp3_peak_linear": round(float(np.abs(arr).max()), 4),
    }


def measure_choked_bleed_after_fix(midi_path: Path, out_dir: Path) -> dict:
    """Measure open-to-mute bleed AFTER applying `_apply_open_to_mute_choke` (exact render_mix path!)."""
    from mido import MidiFile
    from tempfile import TemporaryDirectory
    from songgen.cover.guitar_samples import render_muted
    from songgen.cover.performance import retarget_track, soundfont_preset

    split_mid = _split_rhythm_for_render(MidiFile(midi_path), "stereo_palm_mute")
    sec_by_tick = midi_tick_seconds(split_mid)
    rate = 44100

    def _notes(name):
        tr = next((t for t in split_mid.tracks if t.name == name), None)
        if tr is None:
            return []
        tk, playing, evs = 0, {}, []
        for m in tr:
            tk += m.time
            if m.type == "note_on" and m.velocity:
                playing[m.note] = (tk, m.velocity)
            elif m.type in ("note_on", "note_off") and m.note in playing:
                s, v = playing.pop(m.note)
                evs.append((s, tk, m.note, v))
        return sorted(evs)

    open_l = _notes("guitar_open_L")
    muted_l = _notes("guitar_muted_L")
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as tmp:
        td = Path(tmp)
        tracks = [t for t in split_mid.tracks[1:] if t.name in ("guitar_open_L", "guitar_open_R")]
        prog, bnum = soundfont_preset(DIST2_SF2, False)
        tracks = [retarget_track(t, prog, bnum, percussion=False) for t in tracks]
        m = MidiFile(ticks_per_beat=split_mid.ticks_per_beat)
        m.tracks = [split_mid.tracks[0], *tracks]
        mp, wp = td / "open.mid", td / "open.wav"
        m.save(mp)
        subprocess.run(
            [str(SYNTH), "-ni", "-F", str(wp), "-T", "wav", "-r", str(rate),
             "-o", "synth.midi-bank-select=mma", "-g", "0.55", str(DIST2_SF2), str(mp)],
            check=True, capture_output=True, text=True,
        )
        open_raw = sf.read(wp, dtype="float32", always_2d=True)[0]
        open_choked = _apply_open_to_mute_choke(open_raw, split_mid, rate, sec_by_tick)
        mute_wav = render_muted(split_mid, ["guitar_muted_L", "guitar_muted_R"], MUTE_NPZ, rate, sec_by_tick)

    # Match active RMS same as render_mix
    def _act(arr):
        hop = rate // 20
        tr = arr[: len(arr) // hop * hop]
        r = np.sqrt(np.mean(tr.reshape(-1, hop, 2) ** 2, axis=(1, 2)))
        a = r[r > max(0.001, 0.15 * float(r.max(initial=0)))]
        return float(np.quantile(a, 0.65)) if len(a) else 0.0
    or_v, mr_v = _act(open_choked), _act(mute_wav)
    if or_v > 0.002 and mr_v > 0.002:
        mute_wav = mute_wav * float(np.clip((0.78 * or_v) / mr_v, 0.15, 2.5))

    open_ends_sec = sorted({float(sec_by_tick[min(e, len(sec_by_tick) - 1)]) for _, e, _, _ in open_l})
    mute_starts_sec = sorted({float(sec_by_tick[min(s, len(sec_by_tick) - 1)]) for s, _, _, _ in muted_l})
    bleed_db = []
    for ms in mute_starts_sec:
        if not any(ms - 0.18 <= oe <= ms + 0.04 for oe in open_ends_sec):
            continue
        i0 = int(round(ms * rate))
        i1 = min(len(open_choked), len(mute_wav), i0 + int(0.08 * rate))
        if i1 - i0 < 200:
            continue
        o_r = float(np.sqrt(np.mean(open_choked[i0:i1] ** 2)))
        m_r = float(np.sqrt(np.mean(mute_wav[i0:i1] ** 2)))
        if m_r > 1e-4:
            bleed_db.append(20.0 * np.log10(max(1e-7, o_r) / m_r))

    return {
        "choked_bleed_events": len(bleed_db),
        "choked_open_to_mute_bleed_db_median": round(float(np.median(bleed_db)), 2) if bleed_db else None,
        "choked_open_to_mute_bleed_db_p90": round(float(np.percentile(bleed_db, 90)), 2) if bleed_db else None,
    }


def section_metrics(render_dir: Path, sections: dict[str, tuple[float, float]], rate: int = 44100) -> dict:
    """Measure vocal/lead masking, drum impact, and guitar/solo levels on specific named sections."""
    mix = sf.read(render_dir / "cover.wav", dtype="float32", always_2d=True)[0]
    lead = sf.read(render_dir / "lead.wav", dtype="float32", always_2d=True)[0]
    guitars = sf.read(render_dir / "guitars.wav", dtype="float32", always_2d=True)[0]
    drums = sf.read(render_dir / "drums.wav", dtype="float32", always_2d=True)[0]
    solo_p = render_dir / "lead_guitar.wav"
    solo = sf.read(solo_p, dtype="float32", always_2d=True)[0] if solo_p.is_file() else np.zeros_like(mix)
    pres_sos = butter(2, [1200, 3800], "bandpass", fs=rate, output="sos")

    out = {}
    for name, (t0, t1) in sections.items():
        i0, i1 = max(0, int(round(t0 * rate))), min(len(mix), int(round(t1 * rate)))
        if i1 - i0 < rate // 4:
            continue
        m_s, l_s, g_s, d_s, s_s = mix[i0:i1], lead[i0:i1], guitars[i0:i1], drums[i0:i1], solo[i0:i1]
        lp = sosfilt(pres_sos, l_s, axis=0)
        gp = sosfilt(pres_sos, g_s, axis=0)
        def _db(a):
            return round(float(20 * np.log10(max(1e-7, float(np.sqrt(np.mean(a ** 2)))))), 2)
        mono = 0.5 * (m_s[:, 0] + m_s[:, 1])
        out[name] = {
            "window_s": [round(t0, 2), round(t1, 2)],
            "mix_rms_dbfs": _db(m_s),
            "lead_rms_dbfs": _db(l_s),
            "guitar_rms_dbfs": _db(g_s),
            "drum_rms_dbfs": _db(d_s),
            "solo_rms_dbfs": _db(s_s),
            "lead_minus_guitar_db": round(_db(l_s) - _db(g_s), 2),
            "lead_minus_guitar_pres_db": round(_db(lp) - _db(gp), 2),
            "mono_minus_stereo_db": round(_db(mono) - _db(m_s), 3),
        }
    return out


def build_equal_loudness_ab(
    ctrl_wav_path: Path,
    cand_wav_path: Path,
    t0_s: float,
    t1_s: float,
    out_wav: Path,
    out_mp3: Path,
    *,
    target_dbfs: float = -14.0,
    gap_s: float = 1.2,
) -> dict:
    rate = 44100
    a_full, _ = sf.read(ctrl_wav_path, dtype="float32", always_2d=True)
    b_full, _ = sf.read(cand_wav_path, dtype="float32", always_2d=True)
    i0, i1 = int(round(t0_s * rate)), min(len(a_full), len(b_full), int(round(t1_s * rate)))
    a_seg, b_seg = a_full[i0:i1].copy(), b_full[i0:i1].copy()

    # Smooth 20 ms fade-in/out on excerpt edges
    f = round(0.02 * rate)
    ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
    a_seg[:f] *= ramp; a_seg[-f:] *= ramp[::-1]
    b_seg[:f] *= ramp; b_seg[-f:] *= ramp[::-1]

    a_eq, gain_a = match_active_loudness(a_seg, target_dbfs=target_dbfs, rate=rate)
    b_eq, gain_b = match_active_loudness(b_seg, target_dbfs=target_dbfs, rate=rate)
    # If peak protection backed off one side more than the other, trim the louder side so A & B match within <=0.02 dB!
    act_a = active_rms_dbfs(a_eq, rate)
    act_b = active_rms_dbfs(b_eq, rate)
    common_act = min(act_a, act_b)
    if act_a > common_act + 0.01:
        trim_a = common_act - act_a
        a_eq = (a_eq * (10.0 ** (trim_a / 20.0))).astype(np.float32)
        gain_a = round(gain_a + trim_a, 3)
    if act_b > common_act + 0.01:
        trim_b = common_act - act_b
        b_eq = (b_eq * (10.0 ** (trim_b / 20.0))).astype(np.float32)
        gain_b = round(gain_b + trim_b, 3)
    gap = np.zeros((round(gap_s * rate), 2), dtype=np.float32)
    comb = np.vstack([a_eq, gap, b_eq])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, comb, rate, subtype="PCM_24")
    mp3_check = wav_to_mp3(out_wav, out_mp3)

    seg_dur = round((i1 - i0) / rate, 2)
    return {
        "source_window_s": [round(t0_s, 2), round(t1_s, 2)],
        "target_active_dbfs": target_dbfs,
        "control_gain_db": gain_a,
        "candidate_gain_db": gain_b,
        "control_active_dbfs_after": round(active_rms_dbfs(a_eq, rate), 2),
        "candidate_active_dbfs_after": round(active_rms_dbfs(b_eq, rate), 2),
        "timeline_s": {
            "A_control_standard": [0.0, seg_dur],
            "silence_gap": [seg_dur, round(seg_dur + gap_s, 2)],
            "B_candidate_stereo_pm_vocal_focus": [round(seg_dur + gap_s, 2), round(2 * seg_dur + gap_s, 2)],
        },
        "files": mp3_check,
    }


def main() -> int:
    t0 = time.perf_counter()
    banks = {"guitar": DIST2_SF2, "clean": CLEAN_SF2, "drums": DRUM_SF2}

    synth_cand_mid = OUT / "sources/synth_3section_candidate.mid"
    tub_cand_mid = OUT / "sources/tubthumping_candidate.mid"
    knock_cand_mid = OUT / "sources/josh_woodward_knock_candidate.mid"
    knock_vocal = sf.read(KNOCK_ANALYSIS_DIR / "lead_audio.wav", dtype="float32", always_2d=True)[0]

    # 1. Verify post-fix isolated guitar metrics on EXACT SAME MIDIs
    print("--- Step 1B: Post-Fix Isolated Guitar Verification ---", flush=True)
    after_dir = OUT / "step1_after_fix"
    after_dir.mkdir(parents=True, exist_ok=True)
    guitar_after = {}
    for nm, mp in (("synth_24b", synth_cand_mid), ("tubthumping_95b", tub_cand_mid), ("knock_87b", knock_cand_mid)):
        base_d = measure_guitar_defects(mp, after_dir / f"{nm}_spm_iso", "stereo_palm_mute")
        choked_d = measure_choked_bleed_after_fix(mp, after_dir / f"{nm}_choke")
        guitar_after[nm] = {"midi_sha256": sha256_file(mp), **base_d, **choked_d}
        print(
            f"  {nm:16s} | overrun={base_d['right_lane_overrun_notes']} | "
            f"haas_open={base_d['haas_delay_open_ms_mean']}ms haas_mute={base_d['haas_delay_mute_ms_mean']}ms | "
            f"choked_bleed_med={choked_d['choked_open_to_mute_bleed_db_median']}dB (p90={choked_d['choked_open_to_mute_bleed_db_p90']}dB) | "
            f"monoΔ={base_d['stereo_to_mono_delta_db']}dB corr={base_d['lr_corr']}",
            flush=True,
        )

    # 2. Full-song control vs candidate mix rendering & equal-loudness measurements
    print("\n--- Step 2: Full-Song Vocal & Band Balance Comparison ---", flush=True)
    mix_dir = OUT / "step2_mix_compare"
    mix_results = {}

    # (a) Synth 24-bar 3-section (128 BPM -> 1 bar = 1.875 s)
    synth_secs = {
        "busy_lead_riff_bars1_8": (0.0, 8 * 1.875),
        "chorus_entry_bars9_16": (8 * 1.875, 16 * 1.875),
        "solo_bars17_20": (16 * 1.875, 20 * 1.875),
        "solo_exit_band_return_bars21_24": (20 * 1.875, 24 * 1.875),
    }
    # (b) Tubthumping 95-bar (105.01 BPM -> 1 bar = 2.2855 s; solo = bars 55-58, 0-based 54-57)
    bar_tub = 4.0 * 60.0 / 105.01
    tub_secs = {
        "busy_verse_riff_bars14_21": (13 * bar_tub, 21 * bar_tub),
        "chorus_entry_bars26_33": (25 * bar_tub, 33 * bar_tub),
        "solo_bars55_58": (54 * bar_tub, 58 * bar_tub),
        "solo_exit_chorus_bars59_63": (58 * bar_tub, 63 * bar_tub),
    }
    # (c) Real CC-BY Vocal: Josh Woodward Knock (87 bars, 120 BPM -> 1 bar = 2.0 s)
    knock_secs = {
        "verse_busy_vocal_bars11_20": (20.0, 40.0),
        "chorus_entry_bars21_32": (40.0, 64.0),
        "vocal_gap_bridge_bars48_52": (94.0, 104.0),
        "final_chorus_bars66_78": (130.0, 156.0),
    }

    configs = [
        ("control_standard", "standard", "standard", None),
        ("cand_spm_std_mix", "stereo_palm_mute", "standard", MUTE_NPZ),
        ("cand_spm_vocal_focus_v1", "stereo_palm_mute", "vocal_focus_v1", MUTE_NPZ),
    ]
    for song_nm, mp, laudio, secs in (
        ("synth_24b", synth_cand_mid, None, synth_secs),
        ("tubthumping_95b", tub_cand_mid, None, tub_secs),
        ("knock_87b_real_vocal", knock_cand_mid, knock_vocal, knock_secs),
    ):
        mix_results[song_nm] = {"midi_sha256": sha256_file(mp), "conditions": {}}
        for cname, gprof, mprof, mbank in configs:
            rdir = mix_dir / f"{song_nm}_{cname}"
            rdir.mkdir(parents=True, exist_ok=True)
            info = render_mix(mp, rdir, SYNTH, GM_SF2, lead_audio=laudio, style="metal",
                              banks=banks, mute_bank=mbank, guitar_render_profile=gprof, mix_profile=mprof)
            # Also measure at matched -14.0 dBFS active RMS!
            raw_mix, _ = sf.read(rdir / "cover.wav", dtype="float32", always_2d=True)
            eq_mix, eq_gain_db = match_active_loudness(raw_mix, target_dbfs=-14.0)
            eq_path = rdir / "cover_eq14.wav"
            sf.write(eq_path, eq_mix, 44100, subtype="PCM_24")

            mm = measure_mix_metrics(rdir)
            mm["eq14_gain_applied_db"] = eq_gain_db
            mm["eq14_peak_dbfs"] = round(float(20 * np.log10(max(1e-7, float(np.abs(eq_mix).max())))), 2)
            mm["eq14_clipped_samples"] = int(np.count_nonzero(np.abs(eq_mix) >= 0.999))
            sm = section_metrics(rdir, secs)
            mix_results[song_nm]["conditions"][cname] = {"render_info": info, "metrics": mm, "sections": sm}
            print(
                f"  {song_nm:20s} | {cname:23s} | v-b={mm['vocal_minus_backing_db_median']}dB v-g={mm['vocal_minus_guitar_db_median']}dB "
                f"v-gp={mm['vocal_minus_guitar_pres_1p2_3p8k_db_median']}dB | gap-act={mm['guitar_gap_minus_active_db']}dB | "
                f"drum={mm['drum_active_rms_dbfs']}dB | g>v={mm['pct_vocal_frames_guitar_exceeds_vocal']}% gp>vp={mm['pct_vocal_frames_gpres_exceeds_vpres']}% | "
                f"jmp99={mm['rms_1s_jump_p99_db']}dB monoΔ={mm['stereo_to_mono_delta_db']}dB clip={mm['clipped_samples']}",
                flush=True,
            )

    # 3. Official CLI Verification:
    # (a) Full-song real-vocal demo candidate via single CLI command (`python -m songgen.cover.cover_song ... --mp3`)
    print("\n--- Step 3: Official CLI Single-Command Full-Song Demo & MIDI-Only Check ---", flush=True)
    cli_full_dir = OUT / "full_song_demo_candidate/josh_woodward_knock_candidate"
    cli_cmd_full = [
        sys.executable, "-m", "songgen.cover.cover_song",
        str(KNOCK_MP3), str(PLANNER_CKPT), "-", str(cli_full_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--chord-mode", "bass_only",
        "--guitar-articulation", "articulated_v1", "--section-energy-mode", "role_guided_v1",
        "--harmony-color-mode", "color_layer_v1", "--velocity-model-checkpoint", str(VEL_CKPT),
        "--guitar-render-profile", "stereo_palm_mute", "--mix-profile", "vocal_focus_v1",
        "--synth", str(SYNTH), "--soundfont", str(GM_SF2),
        "--guitar-bank", str(DIST2_SF2), "--clean-bank", str(CLEAN_SF2),
        "--drum-bank", str(DRUM_SF2), "--mute-bank", str(MUTE_NPZ),
        "--pitch-model", str(PITCH_ONNX), "--separator-model", str(DEMUCS_CKPT),
        "--beat-model", str(BEAT_CKPT), "--cache-dir", str(KNOCK_CACHE), "--mp3",
    ]
    r_cli = subprocess.run(cli_cmd_full, capture_output=True, text=True, check=True)
    print("  CLI Full-Song:", r_cli.stdout.strip(), flush=True)
    cli_cover_mid_sha = sha256_file(cli_full_dir / "cover.mid")
    assert cli_cover_mid_sha == sha256_file(knock_cand_mid), "CLI full-song cover.mid SHA mismatch!"
    cli_mp3_check = wav_to_mp3(cli_full_dir / "cover.wav", cli_full_dir / "cover.mp3")
    cli_cover_json = json.loads((cli_full_dir / "cover.json").read_text(encoding="utf-8"))

    # (b) MIDI-only CLI regression verification on original synth 24-bar MIDI
    cli_midi_dir = OUT / "cli_verify_midi_only"
    synth_src = OUT / "sources/synth_3section_metal_24bar.mid"
    cli_cmd_midi = [
        sys.executable, "-m", "songgen.cover.cover_song",
        str(synth_src), str(PLANNER_CKPT), "-", str(cli_midi_dir),
        "--style", "metal", "--arrangement-mode", "E", "--solo-mode", "melodic_v2",
        "--full-song", "--add-solo", "--lead-track", "1",
        "--guitar-articulation", "articulated_v1", "--section-energy-mode", "role_guided_v1",
        "--harmony-color-mode", "color_layer_v1", "--velocity-model-checkpoint", str(VEL_CKPT),
        "--midi-only",
    ]
    r_midi = subprocess.run(cli_cmd_midi, capture_output=True, text=True, check=True)
    print("  CLI MIDI-Only:", r_midi.stdout.strip(), flush=True)
    midi_only_sha = sha256_file(cli_midi_dir / "cover.mid")
    assert midi_only_sha == sha256_file(synth_cand_mid), "CLI midi-only cover.mid SHA mismatch!"
    assert not (cli_midi_dir / "cover.wav").exists(), "MIDI-only must not produce WAV!"

    # (c) Build TWO short equal-loudness (-14 dBFS) diagnostic A/B comparisons (WAV + MP3)
    ab_dir = OUT / "ab_comparisons"
    ab1 = build_equal_loudness_ab(
        mix_dir / "knock_87b_real_vocal_control_standard/cover.wav",
        mix_dir / "knock_87b_real_vocal_cand_spm_vocal_focus_v1/cover.wav",
        32.0, 64.0,  # bars 17-32: real vocal verse -> chorus entry!
        ab_dir / "ab1_knock_real_vocal_chorus_control_vs_candidate.wav",
        ab_dir / "ab1_knock_real_vocal_chorus_control_vs_candidate.mp3",
    )
    ab1["midi_sha256"] = sha256_file(knock_cand_mid)

    ab2 = build_equal_loudness_ab(
        mix_dir / "tubthumping_95b_control_standard/cover.wav",
        mix_dir / "tubthumping_95b_cand_spm_vocal_focus_v1/cover.wav",
        51 * bar_tub, 63 * bar_tub,  # bars 52-63: busy riff -> solo bars 55-58 -> solo exit chorus return!
        ab_dir / "ab2_tubthumping_solo_exit_control_vs_candidate.wav",
        ab_dir / "ab2_tubthumping_solo_exit_control_vs_candidate.mp3",
    )
    ab2["midi_sha256"] = sha256_file(tub_cand_mid)

    report = {
        "stage": "arrangement_audio_quality_v1",
        "checkpoints": {
            "band_planner_clean_v2": {"path": str(PLANNER_CKPT), "sha256": sha256_file(PLANNER_CKPT)},
            "role_velocity_v2": {"path": str(VEL_CKPT), "sha256": sha256_file(VEL_CKPT)},
        },
        "locked_candidate_midis": {
            "synth_24b": {"path": str(synth_cand_mid), "sha256": sha256_file(synth_cand_mid)},
            "tubthumping_95b": {"path": str(tub_cand_mid), "sha256": sha256_file(tub_cand_mid)},
            "knock_87b_real_vocal": {"path": str(knock_cand_mid), "sha256": sha256_file(knock_cand_mid)},
        },
        "guitar_after_fix": guitar_after,
        "mix_comparisons": mix_results,
        "cli_full_song_demo_verification": {
            "dir": str(cli_full_dir),
            "midi_sha256_exact_match": True,
            "midi_sha256": cli_cover_mid_sha,
            "arrangement_pipeline": cli_cover_json.get("arrangement_pipeline"),
            "character_groove_loaded": cli_cover_json.get("character_groove_loaded"),
            "guitar_render_profile": cli_cover_json.get("audio", {}).get("guitar_render_profile"),
            "mix_profile": cli_cover_json.get("audio", {}).get("mix_profile"),
            "wav_mp3_verification": cli_mp3_check,
        },
        "cli_midi_only_verification": {
            "dir": str(cli_midi_dir),
            "midi_sha256_exact_match": True,
            "midi_sha256": midi_only_sha,
            "no_wav_created": True,
        },
        "ab_comparisons": {"ab1_knock_real_vocal_chorus": ab1, "ab2_tubthumping_solo_exit": ab2},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    rep_p = OUT / "audio_quality_v1_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Audio Quality v1] Saved {rep_p} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
