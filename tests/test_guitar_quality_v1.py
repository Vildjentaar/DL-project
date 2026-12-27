"""Unit tests for guitar_articulation='articulated_v1' and guitar_render_profile splitting."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from mido import MidiFile

from songgen.cover import cohesive_band as cb
from songgen.cover.character import SourceChord
from songgen.cover.performance import _split_rhythm_for_render
from songgen.cover.source_aware import Note


def _make_sample_mode_e_inputs():
    bars = 8
    chords = [SourceChord(root=(4 if i < 8 else 9), tones=(0, 7), bass=(4 if i < 8 else 9), origin="inferred") for i in range(16)]
    levels = np.array([0.2, 0.2, 0.2, 0.2, 0.85, 0.85, 0.85, 0.85], dtype=float)
    counts = np.array([8, 8, 8, 8, 24, 24, 24, 24], dtype=float)
    lead_bars = np.ones(bars, dtype=bool)
    lead_notes = [(b * 16 + p, 67 + (p % 5), 4) for b in range(bars) for p in (0, 4, 8, 12)]
    a_notes = [Note("lead", p, pt, d) for p, pt, d in lead_notes]
    for b in range(bars):
        for pos in (0, 4, 6, 8, 12, 14):
            a_notes.append(Note("rhythm", b * 16 + pos, 44, 2))
            a_notes.append(Note("bass", b * 16 + pos, 32, 2))
    return a_notes, chords, levels, False, lead_bars, lead_notes, "metal", bars, counts


def test_articulated_v1_preserves_lead_bass_drums_and_rhythm_pitches_attacks():
    a_notes, chords, levels, flat, lead_bars, lead_notes, style, bars, counts = _make_sample_mode_e_inputs()
    legacy_notes, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, style, bars,
        full_song=True, counts=counts, guitar_articulation="legacy",
    )
    art_notes, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, style, bars,
        full_song=True, counts=counts, guitar_articulation="articulated_v1",
    )
    # Lead, bass, and drums must be 100% identical
    for role in ("lead", "bass", "drums"):
        assert [n for n in legacy_notes if n.role == role] == [n for n in art_notes if n.role == role]

    # Rhythm pitch & main attack steps must be 100% identical
    leg_r = [(n.step, n.pitch, n.kind) for n in legacy_notes if n.role == "rhythm"]
    art_r = [(n.step, n.pitch, n.kind) for n in art_notes if n.role == "rhythm"]
    assert leg_r == art_r

    # Mute gates must be tighter than legacy, and open/sustain must remain distinct from mute
    leg_mute_gates = [n.gate for n in legacy_notes if n.role == "rhythm" and n.kind == "mute"]
    art_mute_gates = [n.gate for n in art_notes if n.role == "rhythm" and n.kind == "mute"]
    art_open_gates = [n.gate for n in art_notes if n.role == "rhythm" and n.kind == "open"]
    art_sus_gates = [n.gate for n in art_notes if n.role == "rhythm" and n.kind == "sustain"]
    assert art_mute_gates and max(art_mute_gates) < min(leg_mute_gates)
    assert max(art_mute_gates) < min(art_open_gates) < min(art_sus_gates)


def test_split_rhythm_for_render_preserves_other_tracks_and_splits_mutes(tmp_path: Path):
    a_notes, chords, levels, flat, lead_bars, lead_notes, style, bars, counts = _make_sample_mode_e_inputs()
    art_notes, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, style, bars,
        full_song=True, counts=counts, guitar_articulation="articulated_v1",
    )
    midi_path = tmp_path / "sample.mid"
    cb.write_articulated_notes_midi(midi_path, art_notes, 120, bars=bars)
    orig = MidiFile(midi_path)

    # Standard profile returns exact original object untouched
    assert _split_rhythm_for_render(orig, "standard") is orig

    # stereo_double creates guitar_open_L and guitar_open_R and leaves lead/bass/drums intact
    dbl = _split_rhythm_for_render(orig, "stereo_double")
    names_dbl = {t.name for t in dbl.tracks[1:]}
    assert {"lead", "bass", "drums", "guitar_open_L", "guitar_open_R"} <= names_dbl
    assert "rhythm" not in names_dbl

    # stereo_palm_mute additionally routes short mute hits to guitar_muted_L / guitar_muted_R
    pm = _split_rhythm_for_render(orig, "stereo_palm_mute")
    names_pm = {t.name for t in pm.tracks[1:]}
    assert {"lead", "bass", "drums", "guitar_open_L", "guitar_open_R", "guitar_muted_L", "guitar_muted_R"} <= names_pm
