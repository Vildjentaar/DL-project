"""Tests for Metal GTX Full keyswitch export, ordering invariants, fallback reporting, and SFZ DI renderer."""

from __future__ import annotations

import json
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack
import numpy as np
import pytest
import soundfile as sf

from songgen.cover.metal_gtx import (
    DEFAULT_METAL_GTX_SFZ,
    KEYSWITCHES,
    MIN_PLAYABLE_MIDI_PITCH,
    apply_metal_amp_cab,
    export_metal_gtx_rhythm,
    render_metal_gtx_sfz_di,
    sfz_note_to_midi,
)


def _make_synthetic_rhythm_cover() -> tuple[MidiFile, list[dict]]:
    """Build a synthetic 2-bar cover MIDI testing all 4 Metal GTX keyswitches (including tick 0)."""
    midi = MidiFile(type=1, ticks_per_beat=480)
    conductor = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=500000, time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    rhythm = MidiTrack([MetaMessage("track_name", name="rhythm", time=0)])
    # Steps 0 (sus down), 4 (mute down), 6 (mute up), 8 (sus up)
    stroke_plan = [
        {"step": 0, "pick": "down", "palm_muted": False},
        {"step": 4, "pick": "down", "palm_muted": True},
        {"step": 6, "pick": "up", "palm_muted": True},
        {"step": 8, "pick": "up", "palm_muted": False},
    ]
    # Simultaneous E5 power chord (40, 47, 52) with slight strum offsets
    events = []
    for st, dur in [(0, 360), (4, 100), (6, 100), (8, 360)]:
        base = st * 120
        for i, p in enumerate((40, 47, 52)):
            events.append((base + i * 4, Message("note_on", note=p, velocity=96 - i * 4, channel=1)))
            events.append((base + dur, Message("note_off", note=p, velocity=0, channel=1)))
    events.sort(key=lambda row: row[0])
    prev = 0
    for tick, msg in events:
        rhythm.append(msg.copy(time=tick - prev))
        prev = tick
    midi.tracks.extend([conductor, rhythm])
    return midi, stroke_plan


def test_sfz_note_parsing_matches_metal_gtx_keyswitches():
    assert sfz_note_to_midi("f0") == 17
    assert sfz_note_to_midi("f#0") == 18
    assert sfz_note_to_midi("g#0") == 20
    assert sfz_note_to_midi("a0") == 21
    assert sfz_note_to_midi("F#1") == MIN_PLAYABLE_MIDI_PITCH == 30
    assert sfz_note_to_midi("C4") == 60


def test_export_metal_gtx_preserves_notes_tempo_and_keyswitch_order():
    midi, plan = _make_synthetic_rhythm_cover()
    exported, stats = export_metal_gtx_rhythm(midi, plan, fallback_chords=1)

    assert stats["musical_notes_exact_match"] is True
    assert stats["tempo_events_exact_match"] is True
    assert stats["keyswitches_before_chord_attack"] is True
    assert stats["keyswitches_below_playable_range"] is True
    assert stats["string_fret_timbre_supported"] is False
    assert stats["fallback_chords"] == 1
    assert stats["musical_note_count_in"] == 12
    assert stats["musical_note_count_out"] == 12
    assert stats["keyswitch_changes"] == {
        "sustain_down": 1,
        "sustain_up": 1,
        "mute_down": 1,
        "mute_up": 1,
    }

    # Explicitly confirm tick-0 keyswitch 17 precedes first musical note 40
    rhy = exported.tracks[1]
    note_ons = [m for m in rhy if m.type == "note_on" and m.velocity > 0]
    assert note_ons[0].note == 17
    assert note_ons[1].note == 40


def test_offline_metal_gtx_sfz_di_and_amp_cab_when_local_sfz_present(tmp_path: Path):
    sfz = Path(__file__).resolve().parents[1] / DEFAULT_METAL_GTX_SFZ
    if not sfz.is_file():
        pytest.skip("Local Metal GTX Full SFZ not installed in this environment")

    midi, plan = _make_synthetic_rhythm_cover()
    exported, _ = export_metal_gtx_rhythm(midi, plan)
    ks_mid = tmp_path / "ks.mid"
    exported.save(ks_mid)

    di_wav = tmp_path / "di.wav"
    di_stats = render_metal_gtx_sfz_di(ks_mid, sfz, di_wav, stereo_double=True)
    assert di_stats["musical_notes_rendered"] == 12
    assert di_stats["keyswitch_notes_suppressed"] == 4
    assert di_stats["notes_rendered_by_articulation"] == {
        "sustain_down": 3,
        "sustain_up": 3,
        "mute_down": 3,
        "mute_up": 3,
    }
    assert di_stats["clipped_samples"] == 0

    # Keyswitch-only MIDI must produce pure silence (keyswitches never sound as musical notes)
    ks_only = MidiFile(type=1, ticks_per_beat=480)
    ks_only.tracks.append(exported.tracks[0])
    ks_track = MidiTrack([
        MetaMessage("track_name", name="rhythm", time=0),
        Message("note_on", note=17, velocity=100, channel=1, time=0),
        Message("note_off", note=17, velocity=0, channel=1, time=10),
        Message("note_on", note=20, velocity=100, channel=1, time=100),
        Message("note_off", note=20, velocity=0, channel=1, time=10),
    ])
    ks_only.tracks.append(ks_track)
    ks_only_mid = tmp_path / "ks_only.mid"
    ks_only.save(ks_only_mid)
    sil_wav = tmp_path / "sil.wav"
    sil_stats = render_metal_gtx_sfz_di(ks_only_mid, sfz, sil_wav, stereo_double=True)
    assert sil_stats["musical_notes_rendered"] == 0
    assert sil_stats["peak_linear"] == 0.0

    # Amp/cab chain produces clean, non-clipping, active-normalized metal guitar audio
    amp_wav = tmp_path / "amp.wav"
    amp_stats = apply_metal_amp_cab(di_wav, amp_wav)
    assert amp_stats["clipped_samples"] == 0
    assert -15.5 <= amp_stats["active_dbfs_after"] <= -12.5
    assert amp_stats["stereo_to_mono_db"] > -3.5
