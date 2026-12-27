"""Unit tests for V1 audio quality fixes: zero right-lane overrun, tempo-independent Haas delay,
open-to-mute choke gate, and guitar-only vocal presence carve (drums/bass untouched)."""

from __future__ import annotations

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
import numpy as np
from scipy.signal import butter, sosfilt

from songgen.cover.performance import (
    _apply_open_to_mute_choke,
    _split_rhythm_for_render,
    _vocal_focus_guitar_carve,
    midi_tick_seconds,
)


def _make_open_then_mute_midi(bpm: int = 80) -> MidiFile:
    tpb = 480
    mid = MidiFile(ticks_per_beat=tpb)
    cond = MidiTrack()
    cond.name = "conductor"
    cond.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    cond.append(MetaMessage("set_tempo", tempo=bpm2tempo(bpm), time=0))
    cond.append(MetaMessage("end_of_track", time=8 * tpb))
    mid.tracks.append(cond)

    rhy = MidiTrack()
    rhy.name = "rhythm"
    rhy.append(Message("program_change", channel=1, program=30, time=0))
    # Beat 0-2: open chord (2.0 beats), Beat 2-2.25: tight palm mute (0.22 beats), Beat 2.5-2.75: palm mute, Beat 3-4: open
    notes = [
        (0, 956, 40, 108), (0, 956, 47, 104),
        (960, 1065, 40, 96), (960, 1065, 47, 92),
        (1200, 1305, 40, 96), (1200, 1305, 47, 92),
        (1440, 1910, 43, 110), (1440, 1910, 50, 106),
    ]
    evs = []
    for s, e, p, v in notes:
        evs.append((s, 1, p, v))
        evs.append((e, 0, p, 0))
    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    cur = 0
    for tk, is_on, p, v in evs:
        rhy.append(Message("note_on" if is_on else "note_off", channel=1, note=p, velocity=v, time=tk - cur))
        cur = tk
    rhy.append(MetaMessage("end_of_track", time=max(0, 8 * tpb - cur)))
    mid.tracks.append(rhy)
    return mid


def test_split_rhythm_zero_right_lane_overrun_and_tempo_independent_haas():
    for bpm in (72, 120, 175):
        mid = _make_open_then_mute_midi(bpm=bpm)
        split = _split_rhythm_for_render(mid, "stereo_palm_mute")
        sec = midi_tick_seconds(split)

        def _notes(name):
            tr = next((t for t in split.tracks if t.name == name), None)
            if tr is None:
                return []
            tk, playing, out = 0, {}, []
            for m in tr:
                tk += m.time
                if m.type == "note_on" and m.velocity:
                    playing[m.note] = tk
                elif m.type in ("note_on", "note_off") and m.note in playing:
                    out.append((playing.pop(m.note), tk, m.note))
            return sorted(out)

        ol, or_ = _notes("guitar_open_L"), _notes("guitar_open_R")
        ml, mr = _notes("guitar_muted_L"), _notes("guitar_muted_R")
        assert len(ol) == len(or_) == 4 and len(ml) == len(mr) == 4
        all_starts = sorted({s for s, _, _ in ol + ml})
        for (sl, el, _), (sr, er, _) in zip(ol + ml, or_ + mr):
            haas_ms = (sec[sr] - sec[sl]) * 1000.0
            assert 4.0 <= haas_ms <= 16.0, f"Haas delay out of tempo-independent bounds at {bpm} BPM: {haas_ms:.2f} ms"
            idx_next = int(np.searchsorted(all_starts, sl + 1))
            if idx_next < len(all_starts):
                assert er <= all_starts[idx_next], f"Right-lane note overran next strike at {bpm} BPM"


def test_open_to_mute_choke_attenuates_tail_in_mute_window():
    mid = _make_open_then_mute_midi(bpm=120)
    split = _split_rhythm_for_render(mid, "stereo_palm_mute")
    sec = midi_tick_seconds(split)
    rate = 44100
    n = round(sec[-1] * rate) + rate // 4
    # Constant tone simulating lingering distorted FluidSynth release tail
    t = np.arange(n, dtype=np.float32) / rate
    open_audio = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 220 * t)], axis=-1).astype(np.float32)
    choked = _apply_open_to_mute_choke(open_audio, split, rate, sec)
    # Beat 0-1.5 (0.0-0.75s) open chord stays intact; Beat 2.0-2.5 (1.05-1.35s) mute window is choked > 20 dB
    open_rms = float(np.sqrt(np.mean(choked[int(0.1 * rate) : int(0.8 * rate)] ** 2)))
    mute_rms = float(np.sqrt(np.mean(choked[int(1.05 * rate) : int(1.35 * rate)] ** 2)))
    assert open_rms > 0.65
    assert 20 * np.log10(max(1e-7, mute_rms) / open_rms) < -20.0


def test_vocal_focus_carve_preserves_drums_bass_and_opens_guitar_in_gaps():
    rate = 44100
    n = rate * 4  # 4 seconds: 0-2s vocal active, 2-4s vocal gap
    t = np.arange(n, dtype=np.float32) / rate
    rng = np.random.default_rng(42)
    # Broadband guitar signal (including 1.3-3.6 kHz presence)
    g_raw = (0.05 * rng.normal(size=(n, 2))).astype(np.float32)
    drums_raw = (0.06 * np.sin(2 * np.pi * 90 * t)[:, None] * np.ones((1, 2), dtype=np.float32))
    bass_raw = (0.05 * np.sin(2 * np.pi * 65 * t)[:, None] * np.ones((1, 2), dtype=np.float32))
    # Lead/vocal active in [0.2s, 1.8s], silent in [2.3s, 3.8s]
    lead = np.zeros((n, 2), dtype=np.float32)
    lead[int(0.2 * rate) : int(1.8 * rate)] = 0.12 * np.sin(2 * np.pi * 1800 * t[int(0.2 * rate) : int(1.8 * rate)])[:, None]

    mixes = {"lead": lead.copy(), "guitars": g_raw.copy(), "drums": drums_raw.copy(), "bass": bass_raw.copy()}
    info = _vocal_focus_guitar_carve(mixes, rate, real_vocal=True)
    # Drums and bass must be 100% untouched!
    assert np.array_equal(mixes["drums"], drums_raw)
    assert np.array_equal(mixes["bass"], bass_raw)
    assert info["drums_ducked_by_vocal"] is False
    # Guitar presence energy must drop during active vocal AND recover in vocal gap!
    sos = butter(2, [1300, 3600], "bandpass", fs=rate, output="sos")
    gp = sosfilt(sos, mixes["guitars"], axis=0)
    rms_act = float(np.sqrt(np.mean(gp[int(0.5 * rate) : int(1.5 * rate)] ** 2)))
    rms_gap = float(np.sqrt(np.mean(gp[int(2.8 * rate) : int(3.7 * rate)] ** 2)))
    assert 20 * np.log10(rms_gap / max(1e-7, rms_act)) > 4.0
