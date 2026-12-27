"""Unit tests for window-aware 4/4 validation and lead selection (integration eval v2)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from mido import Message, MetaMessage, MidiFile, MidiTrack

from songgen.cover.band_cover import select_lead_key, select_lead_key_for_window, write_source_aware_cover
from songgen.cover.band_train import BandPlanner
from songgen.cover.pilot_data import read_parts, read_parts_for_window, validate_window_4_4


def _make_midi_bytes(ts_events, tracks_spec, tpb=480):
    """Build a synthetic MIDI file in memory.

    ts_events: list of (tick, num, den)
    tracks_spec: list of (name, channel, program, [(onset_tick, dur_tick, pitch), ...])
    """
    mid = MidiFile(ticks_per_beat=tpb)
    meta_tr = MidiTrack()
    meta_tr.append(MetaMessage("set_tempo", tempo=500_000, time=0))
    prev = 0
    for tick, num, den in sorted(ts_events, key=lambda x: x[0]):
        meta_tr.append(MetaMessage("time_signature", numerator=num, denominator=den, time=tick - prev))
        prev = tick
    meta_tr.append(MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_tr)

    for name, ch, prog, notes in tracks_spec:
        tr = MidiTrack()
        tr.name = name
        if ch != 9:
            tr.append(Message("program_change", channel=ch, program=prog, time=0))
        evs = []
        for onset, dur, pitch in notes:
            evs.append((onset, 1, pitch))
            evs.append((onset + dur, 0, pitch))
        evs.sort(key=lambda e: (e[0], e[1]))
        last = 0
        for tick, on, pitch in evs:
            tr.append(Message("note_on" if on else "note_off", channel=ch, note=pitch,
                              velocity=90 if on else 0, time=tick - last))
            last = tick
        tr.append(MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    buf = BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def _bar_notes(start_bar_zero, n_bars, pitch=64, tpb=480):
    out = []
    for b in range(start_bar_zero, start_bar_zero + n_bars):
        for beat in range(4):
            out.append(((b * 4 + beat) * tpb, tpb // 2, pitch))
    return out


def test_pure_4_4_matches_legacy_read_parts():
    data = _make_midi_bytes(
        [(0, 4, 4)],
        [("Lead", 0, 80, _bar_notes(0, 8, 67))],
    )
    parts_legacy = read_parts(data)
    parts_win, reason = read_parts_for_window(data, start_bar=1, bars=8)
    assert reason == "ok"
    assert dict(parts_win) == dict(parts_legacy)


def test_meter_change_after_window_allowed_while_legacy_rejects():
    tpb = 480
    # Pure 4/4 for bars 1..8 (beats 0..32), then 2/4 at beat 40
    data = _make_midi_bytes(
        [(0, 4, 4), (40 * tpb, 2, 4), (42 * tpb, 4, 4)],
        [("Lead", 0, 80, _bar_notes(0, 12, 67))],
    )
    assert read_parts(data) == {}  # legacy behavior unchanged
    parts_win, reason = read_parts_for_window(data, start_bar=1, bars=8)
    assert reason == "ok"
    assert len(parts_win) == 1


def test_pre_window_meter_change_downbeat_aligned_vs_misaligned():
    tpb = 480
    # Two 2/4 bars (= 4 beats) before returning to 4/4 at beat 4 -> bar 3 (beat 8) IS aligned
    aligned_data = _make_midi_bytes(
        [(0, 2, 4), (4 * tpb, 4, 4)],
        [("Lead", 0, 80, _bar_notes(2, 8, 67))],
    )
    parts_a, reason_a = read_parts_for_window(aligned_data, start_bar=3, bars=8)
    assert reason_a == "ok" and len(parts_a) == 1

    # One 6/4 bar (= 6 beats) before returning to 4/4 at beat 6 -> bar 4 (beat 12) is 2 beats OFF
    misaligned_data = _make_midi_bytes(
        [(0, 6, 4), (6 * tpb, 4, 4)],
        [("Lead", 0, 80, _bar_notes(3, 8, 67))],
    )
    parts_m, reason_m = read_parts_for_window(misaligned_data, start_bar=4, bars=8)
    assert parts_m == {}
    assert reason_m.startswith("downbeat_misaligned_offset_ticks:")


def test_constant_non_4_4_and_in_window_meter_change_rejected():
    tpb = 480
    for meter in ((3, 4), (6, 8), (2, 4)):
        data = _make_midi_bytes([(0, meter[0], meter[1])], [("Lead", 0, 80, _bar_notes(0, 8, 64))])
        parts, reason = read_parts_for_window(data, start_bar=1, bars=8)
        assert parts == {}
        assert reason == f"non_4_4_at_window_start:{meter[0]}/{meter[1]}"

    # Meter change strictly inside the 8-bar window (beat 16 -> 7/8)
    in_win = _make_midi_bytes(
        [(0, 4, 4), (16 * tpb, 7, 8)],
        [("Lead", 0, 80, _bar_notes(0, 8, 64))],
    )
    parts_in, reason_in = read_parts_for_window(in_win, start_bar=1, bars=8)
    assert parts_in == {}
    assert reason_in.startswith("meter_change_inside_window:7/8")


def test_redundant_overwritten_time_signature_at_tick_zero():
    tpb = 480
    # Overwritten 3/4 -> 4/4 at tick 0, plus redundant 4/4 at beat 16
    data = _make_midi_bytes(
        [(0, 3, 4), (0, 4, 4), (16 * tpb, 4, 4)],
        [("Lead", 0, 80, _bar_notes(0, 8, 64))],
    )
    parts, reason = read_parts_for_window(data, start_bar=1, bars=8)
    assert reason == "ok" and len(parts) == 1


def test_select_lead_key_for_window_preserves_primary_and_falls_back_when_silent():
    # Track "Vocal" has notes ONLY in bars 10..20, Track "Synth" has notes in bars 1..8
    data = _make_midi_bytes(
        [(0, 4, 4)],
        [
            ("Vocal", 0, 52, _bar_notes(10, 10, 72)),
            ("Synth", 1, 80, _bar_notes(0, 8, 64)),
            ("Bass", 2, 33, _bar_notes(0, 20, 40)),
        ],
    )
    parts, reason = read_parts_for_window(data, start_bar=1, bars=8)
    assert reason == "ok"
    # Full-song lead selects Vocal (has "vocal" in name)
    full_key = select_lead_key(parts, None)
    assert full_key[3] == "vocal"

    # In bars 11..18, Vocal IS active -> preserves primary full_song_lead
    key_active, mode_active = select_lead_key_for_window(parts, None, start_bar=11, bars=8)
    assert key_active == full_key
    assert mode_active == "full_song_lead"

    # In bars 1..8, Vocal is silent -> falls back deterministically to Synth (not Bass)
    key_fb, mode_fb = select_lead_key_for_window(parts, None, start_bar=1, bars=8)
    assert key_fb[3] == "synth"
    assert mode_fb == "window_active_fallback"


def test_select_lead_key_for_window_rejects_drums_and_bass_only_window():
    data = _make_midi_bytes(
        [(0, 4, 4)],
        [
            ("Vocal", 0, 52, _bar_notes(10, 8, 72)),
            ("Bass", 2, 33, _bar_notes(0, 18, 40)),
            ("Drums", 9, 0, _bar_notes(0, 18, 36)),
        ],
    )
    parts, reason = read_parts_for_window(data, start_bar=1, bars=8)
    assert reason == "ok"
    with pytest.raises(ValueError, match="No active pitched lead track"):
        select_lead_key_for_window(parts, None, start_bar=1, bars=8)


def test_build_melodic_solo_v2_handles_narrow_bar3_chord_pool():
    """Regression for Stone Sour — Choose: Bar 3 power chord D5 (2, 9) with resolved=72 ([64, 68])."""
    from songgen.cover.character import SourceChord
    from songgen.cover.cohesive_v2 import build_melodic_solo_v2

    # 8 bars of half-bar D5 chords (root=2, tones=(0, 7)) and C5 on bar 4 (root=0 -> resolved=72)
    chords = [SourceChord(root=2, tones=(0, 7), bass=2, origin="inferred") for _ in range(16)]
    chords[14] = SourceChord(root=0, tones=(0, 7), bass=0, origin="inferred")
    chords[15] = SourceChord(root=0, tones=(0, 7), bass=0, origin="inferred")
    lead_notes = [(0, 62, 4), (4, 64, 4), (8, 67, 4), (12, 69, 4)]
    solo_notes, curves = build_melodic_solo_v2(lead_notes, chords, first_bar_one_based=5, solo_bars=4)
    assert len(solo_notes) >= 8
    assert curves["guitar_feature"][-1][1] == 0


def test_mode_e_short_guitar_answer_preserves_band_tracks(tmp_path):
    melody = _bar_notes(0, 3, 67) + _bar_notes(5, 3, 69)
    data = _make_midi_bytes(
        [(0, 4, 4)],
        [("Lead", 0, 80, melody), ("Bass", 1, 33, _bar_notes(0, 8, 40))],
    )
    source = MidiFile(file=BytesIO(data))
    parts = read_parts(data)
    lead_key = select_lead_key(parts, None)
    model = BandPlanner(width=64, conditioned=True).eval()
    model.groove_thresholds = [0.4] * 5
    backing_tracks = {}
    for solo_mode in ("phrased", "melodic_v2"):
        path = tmp_path / f"{solo_mode}.mid"
        report = write_source_aware_cover(
            path, model, source, parts, lead_key, parts[lead_key], 8, 120, "metal",
            mode="E", full_song=True, add_solo=True, solo_mode=solo_mode,
            preserve_source_lead=True,
        )
        rendered = MidiFile(path)
        backing_tracks[solo_mode] = [track for track in rendered.tracks if track.name != "guitar_feature"]
        if solo_mode == "melodic_v2":
            assert report["solo_window_one_based"] == [4, 6]
            assert report["solo_notes"] > 0
            feature = next(track for track in rendered.tracks if track.name == "guitar_feature")
            assert [msg.pitch for msg in feature if msg.type == "pitchwheel"][-1] == 0
        else:
            assert report["solo_notes"] == 0
    assert backing_tracks["phrased"] == backing_tracks["melodic_v2"]
