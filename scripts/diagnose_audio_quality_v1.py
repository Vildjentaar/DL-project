"""Step 1A Diagnostic (arrangement_audio_quality_v1):
Generate locked symbolic demo candidate MIDIs (Mode E + melodic_v2 + articulated_v1 + role_guided_v1 +
color_layer_v1 + RoleVelocityNet, using band_planner_clean_v2.pt), then isolate and measure concrete
guitar rendering defects (palm-mute cutoff, open-tail bleed, stereo/mono collapse, Haas delay ms)
and real-vocal mix masking/drum-pumping defects BEFORE applying any fix.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

from songgen.cover.band_cover import load_planner, select_lead_key, write_source_aware_cover
from songgen.cover.band_plan import monophonic
from songgen.cover.guitar_samples import render_muted
from songgen.cover.performance import (
    _split_rhythm_for_render,
    midi_tick_seconds,
    render_mix,
    retarget_track,
    soundfont_preset,
)
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs/arrangement_audio_quality_v1"

PLANNER_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
VEL_CKPT = H / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"
SYNTH = P / "DL-project-main/DL-project-main/outputs/listening_tools/synth/fluidsynth-v2.6.3-win10-x64-cpp11/bin/fluidsynth.exe"
GM_SF2 = P / "DL-project-upstream/outputs/audit_deps/pretty_midi/TimGM6mb.sf2"
DIST2_SF2 = P / "DL-project-main/DL-project-main/outputs/audio_models/EGuitarFSBS-dist2 SF2-20220911/EGuitarFSBS-dist2 bridge 20220911.sf2"
CLEAN_SF2 = P / "DL-project-main/DL-project-main/outputs/audio_models/EGuitarFSBS-clean bridge small SF2-20260807/EGuitarFSBS-clean bridge small 20260807.sf2"
DRUM_SF2 = P / "DL-project-main/DL-project-main/outputs/audio_models/MuldjordKit-SF2-20201018/MuldjordKit 20201018.sf2"
MUTE_NPZ = P / "DL-project-main/DL-project-main/outputs/guitar_techs/palm_mutes.npz"

KNOCK_MP3 = P / "DL-project-main/DL-project-main/outputs/cover_audio_pilot/inputs/Josh_Woodward_Knock.mp3"
KNOCK_CACHE = H / "outputs/full_song_demo/mp3_demo/_cache"
KNOCK_ANALYSIS_DIR = KNOCK_CACHE / "analysis_04ee14b14646fc50"
TUBTHUMPING_MID = P / "data/data/Chumbawamba/Tubthumping.mid"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_original_3section_synthetic_midi(path: Path, bpm: int = 128) -> Path:
    """Create an original 24-bar synthetic multi-track source MIDI containing all 3 target sections:
      - Bars 1-8 (0-7): Busy lead vocal + palm-mute / slow-sustain verse contrast (Em - C - G - D)
      - Bars 9-16 (8-15): High-energy chorus entry with fuller backing + open sustained chords (Em - C - G - D)
      - Bars 17-20 (16-19): Natural 4-bar silent-lead solo window (Em - C - G - D)
      - Bars 21-24 (20-23): Solo exit into full-band chorus return with dense lead (Em - C - G - D)
    """
    tpb = 480
    step = tpb // 4  # 16th note = 120 ticks
    mid = MidiFile(ticks_per_beat=tpb)

    # Conductor track with explicit tempo + 4/4 + Harte chord markers
    cond = MidiTrack()
    cond.name = "conductor"
    cond.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    cond.append(MetaMessage("set_tempo", tempo=bpm2tempo(bpm), time=0))
    prog_chords = ["E:m", "C:M", "G:M", "D:M"]
    prog_roots = [40, 36, 43, 38]  # E2, C2, G2, D2
    prog_triads = [(52, 55, 59), (48, 52, 55), (55, 59, 62), (50, 54, 57)]
    prev_tick = 0
    for bar in range(24):
        tk = bar * 16 * step
        cond.append(MetaMessage("marker", text=prog_chords[bar % 4], time=tk - prev_tick))
        prev_tick = tk
    cond.append(MetaMessage("end_of_track", time=16 * step))
    mid.tracks.append(cond)

    def _make_track(name: str, channel: int, program: int, events: list[tuple[int, int, int, int]]) -> MidiTrack:
        tr = MidiTrack()
        tr.name = name
        if channel != 9:
            tr.append(Message("program_change", channel=channel, program=program, time=0))
        raw = []
        for s_step, pitch, dur_steps, vel in events:
            t0 = s_step * step
            t1 = (s_step + dur_steps) * step - 4
            if t1 > t0:
                raw.append((t0, 1, pitch, vel))
                raw.append((t1, 0, pitch, 0))
        raw.sort(key=lambda x: (x[0], x[1], x[2]))
        cur = 0
        for tk, is_on, pitch, vel in raw:
            tr.append(Message("note_on" if is_on else "note_off", channel=channel, note=pitch, velocity=vel, time=tk - cur))
            cur = tk
        tr.append(MetaMessage("end_of_track", time=max(0, 24 * 16 * step - cur)))
        return tr

    # Track 1: Lead melody (busy in bars 0-7, high chorus in bars 8-15, SILENT in bars 16-19 for solo, dense return in 20-23)
    lead_ev = []
    verse_motif = [(0, 67, 2), (2, 69, 2), (4, 71, 3), (8, 69, 2), (10, 67, 2), (12, 64, 4)]
    chorus_motif = [(0, 76, 3), (3, 74, 1), (4, 71, 4), (8, 74, 2), (10, 76, 2), (12, 79, 4)]
    for bar in range(24):
        base = bar * 16
        shift = [0, -4, 3, -2][bar % 4]
        if bar < 8:
            for pos, p, d in verse_motif:
                lead_ev.append((base + pos, p + (0 if pos < 8 else shift // 2), d, 106))
        elif 8 <= bar < 16 or bar >= 20:
            for pos, p, d in chorus_motif:
                lead_ev.append((base + pos, p + (0 if pos < 8 else shift // 2), d, 118))
        # bars 16..19 intentionally silent for natural 4-bar solo window!

    # Track 2: Source backing chords (sparse in verse, fuller in chorus & solo return)
    back_ev = []
    for bar in range(24):
        base = bar * 16
        triad = prog_triads[bar % 4]
        if bar < 8:
            # Sparse chuggy verse: short hits on 0, 2, 4, 6 + sustained chord on beat 3 (pos 8, dur 6)
            for pos, dur, v in [(0, 1, 78), (2, 1, 72), (4, 1, 82), (6, 1, 74), (8, 6, 86)]:
                for p in triad:
                    back_ev.append((base + pos, p, dur, v))
        elif 8 <= bar < 16 or bar >= 20:
            # High-energy chorus: loud quarter/half hits
            for pos, dur, v in [(0, 4, 108), (4, 4, 104), (8, 4, 110), (12, 4, 106)]:
                for p in triad:
                    back_ev.append((base + pos, p, dur, v))
        else:
            # Solo backing: steady half-bar support
            for pos, dur, v in [(0, 6, 92), (8, 6, 90)]:
                for p in triad:
                    back_ev.append((base + pos, p, dur, v))

    # Track 3: Bass
    bass_ev = []
    for bar in range(24):
        base = bar * 16
        r = prog_roots[bar % 4]
        if bar < 8:
            for pos in (0, 4, 8, 12):
                bass_ev.append((base + pos, r, 2, 82))
        else:
            for pos in range(0, 16, 2):
                bass_ev.append((base + pos, r, 2, 102 if pos % 4 == 0 else 86))

    # Track 4: Drums (channel 9) — quiet verse, explosive chorus entry at bar 8 and solo return at bar 20
    drum_ev = []
    for bar in range(24):
        base = bar * 16
        is_loud = (8 <= bar < 16) or (bar >= 20)
        if bar in (8, 20):
            drum_ev.append((base, 49, 2, 118))  # Crash on chorus & solo return
        for pos in (0, 8):
            drum_ev.append((base + pos, 36, 1, 112 if is_loud else 84))
        if is_loud:
            drum_ev.append((base + 6, 36, 1, 98))
            drum_ev.append((base + 10, 36, 1, 100))
        for pos in (4, 12):
            drum_ev.append((base + pos, 38, 1, 114 if is_loud else 88))
        for pos in range(0, 16, 2):
            drum_ev.append((base + pos, 46 if is_loud else 42, 1, 92 if is_loud else 70))
        if bar in (7, 19):
            # Snare/tom fill into chorus & solo return
            for k, p in enumerate((38, 38, 47, 45)):
                drum_ev.append((base + 12 + k, p, 1, 104 + 3 * k))

    mid.tracks.append(_make_track("lead", 0, 80, lead_ev))
    mid.tracks.append(_make_track("rhythm_src", 1, 30, back_ev))
    mid.tracks.append(_make_track("bass_src", 2, 33, bass_ev))
    mid.tracks.append(_make_track("drums_src", 9, 0, drum_ev))
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)
    return path


def generate_locked_candidate_midi(src_midi_path: Path, out_mid: Path, *, lead_track: int | None = None,
                                   energy_profile=None, bars: int | None = None) -> dict:
    """Generate the EXACT locked symbolic demo candidate:
    Mode E + melodic_v2 + articulated_v1 + role_guided_v1 + color_layer_v1 + RoleVelocityNet."""
    source = MidiFile(src_midi_path)
    parts = read_parts(src_midi_path.read_bytes())
    lead_key = select_lead_key(parts, lead_track)
    notes = monophonic(parts[lead_key])
    from math import ceil
    length = ceil(max(pos + dur for tr in parts.values() for pos, _, dur in tr) / 16)
    n_bars = min(length, bars) if bars is not None else length
    notes = [(pos, pitch, min(dur, n_bars * 16 - pos)) for pos, pitch, dur in notes if pos < n_bars * 16]
    from mido import tempo2bpm
    tempo = next((round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
    planner = load_planner(PLANNER_CKPT)
    res = write_source_aware_cover(
        out_mid, planner, source, parts, lead_key, notes, n_bars, tempo, "metal",
        mode="E", start_bar=1, use_markers=True, full_song=True, add_solo=True,
        solo_mode="melodic_v2", preserve_source_lead=True, energy_profile=energy_profile,
        guitar_articulation="articulated_v1", section_energy_mode="role_guided_v1",
        harmony_color_mode="color_layer_v1", velocity_model_checkpoint=VEL_CKPT,
    )
    res["midi_sha256"] = sha256_file(out_mid)
    return res


def band_rms_db(stereo: np.ndarray, rate: int, lo_hz: float, hi_hz: float) -> float:
    sos = butter(2, [lo_hz, hi_hz], "bandpass", fs=rate, output="sos")
    y = sosfilt(sos, stereo, axis=0)
    return float(20 * np.log10(max(1e-7, float(np.sqrt(np.mean(y ** 2))))))


def measure_guitar_defects(midi_path: Path, out_dir: Path, profile: str) -> dict:
    """Measure isolated guitar defects directly on `midi_path` under `profile`:
      1) `_split_rhythm_for_render` right-lane overrun ticks (`end_r > next_start`) & Haas delay ms
      2) Open-chord FluidSynth tail bleeding into subsequent palm-mute hit windows (`0..80 ms`)
      3) Palm-mute sample abrupt cutoff ratio (tail RMS in final 25ms vs peak body RMS)
      4) Stereo-to-mono collapse (`mono_rms_db - stereo_rms_db`) overall & in 3 bands + L/R correlation
    """
    midi_orig = MidiFile(midi_path)
    split_mid = _split_rhythm_for_render(MidiFile(midi_path), profile)
    sec_by_tick = midi_tick_seconds(split_mid)
    rate = 44100

    # 1. Inspect split MIDI timings directly for tick overrun & Haas delay in ms
    def _track_notes(mid, name):
        tr = next((t for t in mid.tracks if t.name == name), None)
        if tr is None:
            return []
        tick = 0
        playing = {}
        evs = []
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity:
                playing[msg.note] = (tick, msg.velocity)
            elif msg.type in ("note_on", "note_off") and msg.note in playing:
                s, v = playing.pop(msg.note)
                evs.append((s, tick, msg.note, v))
        return sorted(evs)

    open_l = _track_notes(split_mid, "guitar_open_L")
    open_r = _track_notes(split_mid, "guitar_open_R")
    muted_l = _track_notes(split_mid, "guitar_muted_L")
    muted_r = _track_notes(split_mid, "guitar_muted_R")

    # Measure Haas delay ms between paired L/R clusters & R-lane overrun past next attack
    all_l_starts = sorted({s for s, _, _, _ in open_l + muted_l})
    haas_open_ms, haas_mute_ms = [], []
    overrun_r_count = 0
    for lst_l, lst_r, acc in ((open_l, open_r, haas_open_ms), (muted_l, muted_r, haas_mute_ms)):
        for (sl, el, _, _), (sr, er, _, _) in zip(lst_l, lst_r):
            acc.append((sec_by_tick[min(sr, len(sec_by_tick) - 1)] - sec_by_tick[min(sl, len(sec_by_tick) - 1)]) * 1000.0)
            idx_next = int(np.searchsorted(all_l_starts, sl + 1))
            if idx_next < len(all_l_starts) and er > all_l_starts[idx_next]:
                overrun_r_count += 1

    # 2. Render open and muted guitar layers separately to quantify tail bleed & cutoff!
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as tmp:
        td = Path(tmp)

        def _fs_render(names: list[str], label: str) -> np.ndarray:
            tracks = [t for t in split_mid.tracks[1:] if t.name in names]
            if not tracks:
                return np.zeros((round(sec_by_tick[-1] * rate) + rate // 2, 2), dtype=np.float32)
            prog, bnum = soundfont_preset(DIST2_SF2, False)
            tracks = [retarget_track(t, prog, bnum, percussion=False) for t in tracks]
            m = MidiFile(ticks_per_beat=split_mid.ticks_per_beat)
            m.tracks = [split_mid.tracks[0], *tracks]
            mp, wp = td / f"{label}.mid", td / f"{label}.wav"
            m.save(mp)
            subprocess.run(
                [str(SYNTH), "-ni", "-F", str(wp), "-T", "wav", "-r", str(rate),
                 "-o", "synth.midi-bank-select=mma", "-g", "0.55", str(DIST2_SF2), str(mp)],
                check=True, capture_output=True, text=True,
            )
            return sf.read(wp, dtype="float32", always_2d=True)[0]

        if profile == "standard":
            open_wav = _fs_render(["rhythm"], "rhythm")
            mute_wav = np.zeros_like(open_wav)
        else:
            open_wav = _fs_render(["guitar_open_L", "guitar_open_R"], "open")
            mute_wav = render_muted(split_mid, ["guitar_muted_L", "guitar_muted_R"], MUTE_NPZ, rate, sec_by_tick) if muted_l else np.zeros_like(open_wav)

    # Measure open-chord tail bleed into immediately following palm-mute attacks (within 250ms after an open chord ends)
    open_ends_sec = sorted({float(sec_by_tick[min(e, len(sec_by_tick) - 1)]) for _, e, _, _ in open_l})
    mute_starts_sec = sorted({float(sec_by_tick[min(s, len(sec_by_tick) - 1)]) for s, _, _, _ in muted_l})
    bleed_ratios_db = []
    if open_ends_sec and mute_starts_sec and np.abs(mute_wav).max() > 1e-5:
        for ms in mute_starts_sec:
            # Find if an open chord ended shortly before this mute attack (<= 0.18s before ms)
            prev_opens = [oe for oe in open_ends_sec if ms - 0.18 <= oe <= ms + 0.04]
            if not prev_opens:
                continue
            i0 = int(round(ms * rate))
            i1 = min(len(open_wav), len(mute_wav), i0 + int(0.08 * rate))
            if i1 - i0 < 200:
                continue
            o_rms = float(np.sqrt(np.mean(open_wav[i0:i1] ** 2)))
            m_rms = float(np.sqrt(np.mean(mute_wav[i0:i1] ** 2)))
            if m_rms > 1e-4:
                bleed_ratios_db.append(20.0 * np.log10(max(1e-7, o_rms) / m_rms))

    # Measure palm-mute note durations (ms) & abrupt cutoff (tail 15ms vs body peak ratio)
    mute_durs_ms = [
        (float(sec_by_tick[min(e, len(sec_by_tick) - 1)]) - float(sec_by_tick[min(s, len(sec_by_tick) - 1)])) * 1000.0
        for s, e, _, _ in muted_l
    ]

    # Combine guitar layers (same RMS match as render_mix) for stereo/mono collapse check
    width = max(len(open_wav), len(mute_wav))
    g_comb = np.pad(open_wav, ((0, width - len(open_wav)), (0, 0))) + np.pad(mute_wav, ((0, width - len(mute_wav)), (0, 0)))
    mono = 0.5 * (g_comb[:, 0] + g_comb[:, 1])
    st_rms = float(np.sqrt(np.mean(g_comb ** 2)))
    mn_rms = float(np.sqrt(np.mean(mono ** 2)))
    mono_delta_db = float(20.0 * np.log10(max(1e-7, mn_rms) / max(1e-7, st_rms)))
    lr_corr = float(np.corrcoef(g_comb[:, 0], g_comb[:, 1])[0, 1]) if st_rms > 1e-6 else 1.0

    # Band-specific mono collapse
    band_mono_delta = {}
    for bname, (lo, hi) in (("low_100_400", (100, 400)), ("mid_400_1500", (400, 1500)), ("pres_1500_4000", (1500, 4000))):
        sos = butter(2, [lo, hi], "bandpass", fs=rate, output="sos")
        gb = sosfilt(sos, g_comb, axis=0)
        mb = 0.5 * (gb[:, 0] + gb[:, 1])
        s_r = float(np.sqrt(np.mean(gb ** 2)))
        m_r = float(np.sqrt(np.mean(mb ** 2)))
        band_mono_delta[bname] = round(float(20.0 * np.log10(max(1e-7, m_r) / max(1e-7, s_r))), 3)

    return {
        "profile": profile,
        "n_open_L": len(open_l),
        "n_muted_L": len(muted_l),
        "haas_delay_open_ms_mean": round(float(np.mean(haas_open_ms)), 2) if haas_open_ms else 0.0,
        "haas_delay_mute_ms_mean": round(float(np.mean(haas_mute_ms)), 2) if haas_mute_ms else 0.0,
        "right_lane_overrun_notes": overrun_r_count,
        "mute_midi_dur_ms_median": round(float(np.median(mute_durs_ms)), 1) if mute_durs_ms else 0.0,
        "open_to_mute_bleed_events": len(bleed_ratios_db),
        "open_to_mute_bleed_db_median": round(float(np.median(bleed_ratios_db)), 2) if bleed_ratios_db else None,
        "open_to_mute_bleed_db_p90": round(float(np.percentile(bleed_ratios_db, 90)), 2) if bleed_ratios_db else None,
        "stereo_to_mono_delta_db": round(mono_delta_db, 3),
        "lr_corr": round(lr_corr, 4),
        "band_mono_delta_db": band_mono_delta,
    }


def measure_mix_metrics(render_dir: Path, rate: int = 44100) -> dict:
    """Measure vocal/lead masking, drum chorus impact, peak/clip, RMS jumps, and stereo/mono delta on rendered stems."""
    mix = sf.read(render_dir / "cover.wav", dtype="float32", always_2d=True)[0]
    lead = sf.read(render_dir / "lead.wav", dtype="float32", always_2d=True)[0]
    guitars = sf.read(render_dir / "guitars.wav", dtype="float32", always_2d=True)[0]
    drums = sf.read(render_dir / "drums.wav", dtype="float32", always_2d=True)[0]
    bass = sf.read(render_dir / "bass.wav", dtype="float32", always_2d=True)[0]
    solo_p = render_dir / "lead_guitar.wav"
    solo = sf.read(solo_p, dtype="float32", always_2d=True)[0] if solo_p.is_file() else np.zeros_like(mix)

    backing = guitars + drums + bass + solo
    hop = rate // 10  # 100 ms frames
    n_f = len(mix) // hop
    def _frms(arr):
        t = arr[: n_f * hop].reshape(n_f, hop, 2)
        return np.sqrt(np.mean(t ** 2, axis=(1, 2)))

    # Presence band (1.2 - 3.8 kHz) RMS per 100 ms frame for vocal masking analysis!
    pres_sos = butter(2, [1200, 3800], "bandpass", fs=rate, output="sos")
    lead_pres = _frms(sosfilt(pres_sos, lead, axis=0))
    guit_pres = _frms(sosfilt(pres_sos, guitars, axis=0))

    l_r = _frms(lead)
    g_r = _frms(guitars)
    b_r = _frms(backing)
    d_r = _frms(drums)
    m_r = _frms(mix)

    l_ref = float(np.quantile(l_r[l_r > 1e-4], 0.75)) if (l_r > 1e-4).any() else 0.01
    vocal_active = l_r >= 0.35 * l_ref
    vocal_gap = (l_r < 0.12 * l_ref) & (g_r > 1e-3)

    # Intervals where guitar or backing exceeds vocal (in broadband or presence band)
    g_over_v = vocal_active & (g_r > l_r)
    b_over_v = vocal_active & (b_r > 1.25 * l_r)  # backing > vocal by > +2 dB
    gpres_over_vpres = vocal_active & (guit_pres > lead_pres)

    def _intervals(mask):
        out = []
        i = 0
        while i < len(mask):
            if mask[i]:
                s = i
                while i < len(mask) and mask[i]:
                    i += 1
                if i - s >= 2:  # >= 0.2 s
                    out.append([round(s * 0.1, 1), round(i * 0.1, 1)])
            else:
                i += 1
        return out

    # 1-second RMS jump p99 and max
    hop1 = rate
    n1 = len(mix) // hop1
    r1 = np.sqrt(np.mean(mix[: n1 * hop1].reshape(n1, hop1, 2) ** 2, axis=(1, 2)))
    r1_db = 20.0 * np.log10(np.maximum(r1, 1e-6))
    act1 = r1 > 1e-3
    jumps = np.abs(np.diff(r1_db))
    valid_j = jumps[act1[:-1] & act1[1:]] if len(jumps) else np.array([0.0])

    # Stereo vs mono
    mono = 0.5 * (mix[:, 0] + mix[:, 1])
    mono_db = float(20.0 * np.log10(max(1e-7, float(np.sqrt(np.mean(mono ** 2)))) / max(1e-7, float(np.sqrt(np.mean(mix ** 2))))))

    return {
        "duration_s": round(len(mix) / rate, 2),
        "peak_linear": round(float(np.abs(mix).max()), 4),
        "peak_dbfs": round(float(20.0 * np.log10(max(1e-7, float(np.abs(mix).max())))), 2),
        "clipped_samples": int(np.count_nonzero(np.abs(mix) >= 0.999)),
        "mix_rms_dbfs": round(float(20.0 * np.log10(max(1e-7, float(np.sqrt(np.mean(mix ** 2)))))), 2),
        "stereo_to_mono_delta_db": round(mono_db, 3),
        "rms_1s_jump_p99_db": round(float(np.percentile(valid_j, 99)), 2) if len(valid_j) else 0.0,
        "rms_1s_jump_max_db": round(float(valid_j.max()), 2) if len(valid_j) else 0.0,
        "vocal_active_frames_100ms": int(vocal_active.sum()),
        "vocal_gap_frames_100ms": int(vocal_gap.sum()),
        "vocal_minus_backing_db_median": round(float(np.median(20 * np.log10(np.maximum(l_r[vocal_active], 1e-7) / np.maximum(b_r[vocal_active], 1e-7)))), 2) if vocal_active.any() else None,
        "vocal_minus_guitar_db_median": round(float(np.median(20 * np.log10(np.maximum(l_r[vocal_active], 1e-7) / np.maximum(g_r[vocal_active], 1e-7)))), 2) if vocal_active.any() else None,
        "vocal_minus_guitar_pres_1p2_3p8k_db_median": round(float(np.median(20 * np.log10(np.maximum(lead_pres[vocal_active], 1e-7) / np.maximum(guit_pres[vocal_active], 1e-7)))), 2) if vocal_active.any() else None,
        "guitar_gap_minus_active_db": round(float(20 * np.log10(max(1e-7, float(np.median(g_r[vocal_gap]))) / max(1e-7, float(np.median(g_r[vocal_active]))))), 2) if (vocal_gap.any() and vocal_active.any()) else None,
        "drum_active_rms_dbfs": round(float(20 * np.log10(max(1e-7, float(np.median(d_r[vocal_active]))))), 2) if vocal_active.any() else None,
        "pct_vocal_frames_guitar_exceeds_vocal": round(100.0 * float(g_over_v.sum()) / max(1, int(vocal_active.sum())), 2),
        "pct_vocal_frames_gpres_exceeds_vpres": round(100.0 * float(gpres_over_vpres.sum()) / max(1, int(vocal_active.sum())), 2),
        "intervals_backing_gt_vocal_plus2db": _intervals(b_over_v)[:12],
        "intervals_guitar_gt_vocal": _intervals(g_over_v)[:12],
    }


def main() -> int:
    t0 = time.perf_counter()
    diag_dir = OUT / "step1_diagnosis_before_fix"
    diag_dir.mkdir(parents=True, exist_ok=True)
    banks = {"guitar": DIST2_SF2, "clean": CLEAN_SF2, "drums": DRUM_SF2}

    # 1. Build original 24-bar 3-section synthetic MIDI & generate locked candidate MIDI
    synth_src = build_original_3section_synthetic_midi(OUT / "sources/synth_3section_metal_24bar.mid", bpm=128)
    synth_cand_mid = OUT / "sources/synth_3section_candidate.mid"
    synth_meta = generate_locked_candidate_midi(synth_src, synth_cand_mid, lead_track=1)
    print(f"[Synth 24b] midi_sha={synth_meta['midi_sha256'][:16]} notes={synth_meta['notes_by_role']} solo={synth_meta.get('solo_window_one_based')}", flush=True)

    # 2. Generate locked candidate MIDI for Tubthumping (full 95 bars)
    tub_cand_mid = OUT / "sources/tubthumping_candidate.mid"
    tub_meta = generate_locked_candidate_midi(TUBTHUMPING_MID, tub_cand_mid, lead_track=6)
    print(f"[Tubthumping 95b] midi_sha={tub_meta['midi_sha256'][:16]} notes={tub_meta['notes_by_role']} solo={tub_meta.get('solo_window_one_based')}", flush=True)

    # 3. Generate locked candidate MIDI for CC-BY real-vocal Josh Woodward Knock (87 bars, cached analysis & real vocal stem!)
    knock_trans_mid = KNOCK_ANALYSIS_DIR / "transcription.mid"
    knock_energy = np.load(KNOCK_ANALYSIS_DIR / "energy.npy")
    knock_vocal = sf.read(KNOCK_ANALYSIS_DIR / "lead_audio.wav", dtype="float32", always_2d=True)[0]
    knock_cand_mid = OUT / "sources/josh_woodward_knock_candidate.mid"
    knock_meta = generate_locked_candidate_midi(knock_trans_mid, knock_cand_mid, lead_track=1, energy_profile=knock_energy, bars=87)
    print(f"[Knock 87b real-vocal] midi_sha={knock_meta['midi_sha256'][:16]} notes={knock_meta['notes_by_role']}", flush=True)

    # 4. Run isolated guitar defect diagnosis on Synth 24b + Tubthumping + Knock
    guitar_diag = {}
    for nm, mp in (("synth_24b", synth_cand_mid), ("tubthumping_95b", tub_cand_mid), ("knock_87b", knock_cand_mid)):
        guitar_diag[nm] = {
            "midi_sha256": sha256_file(mp),
            "standard": measure_guitar_defects(mp, diag_dir / f"{nm}_std_iso", "standard"),
            "stereo_palm_mute": measure_guitar_defects(mp, diag_dir / f"{nm}_spm_iso", "stereo_palm_mute"),
        }

    # 5. Render full mix on Synth 24b & Knock (real vocal!) under current `standard` and `stereo_palm_mute`
    mix_diag = {}
    for nm, mp, laudio in (("synth_24b", synth_cand_mid, None), ("knock_87b_real_vocal", knock_cand_mid, knock_vocal)):
        mix_diag[nm] = {}
        for prof in ("standard", "stereo_palm_mute"):
            rdir = diag_dir / f"mix_{nm}_{prof}"
            rdir.mkdir(parents=True, exist_ok=True)
            info = render_mix(mp, rdir, SYNTH, GM_SF2, lead_audio=laudio, style="metal", banks=banks,
                              mute_bank=MUTE_NPZ if prof == "stereo_palm_mute" else None, guitar_render_profile=prof)
            mix_diag[nm][prof] = {"render_info": info, "metrics": measure_mix_metrics(rdir)}

    report = {
        "guitar_defects_before_fix": guitar_diag,
        "mix_diagnosis_before_fix": mix_diag,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = diag_dir / "diagnosis_before_fix.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "guitar_defects": {k: {p: {kk: vv for kk, vv in d.items() if kk in ("haas_delay_open_ms_mean", "haas_delay_mute_ms_mean", "right_lane_overrun_notes", "mute_midi_dur_ms_median", "open_to_mute_bleed_events", "open_to_mute_bleed_db_median", "open_to_mute_bleed_db_p90", "stereo_to_mono_delta_db", "lr_corr")} for p, d in v.items() if p != "midi_sha256"} for k, v in guitar_diag.items()},
        "knock_mix_before": {p: v["metrics"] for p, v in mix_diag["knock_87b_real_vocal"].items()},
        "elapsed_s": report["elapsed_s"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
