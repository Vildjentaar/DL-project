"""Unit tests for Stage 2 H0 harmony_color_mode='color_layer_v1' and Stage 3 RoleVelocityNet."""

from __future__ import annotations

import numpy as np
import torch
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from songgen.cover import cohesive_band as cb
from songgen.cover.character import SourceChord
from songgen.cover.source_aware import Note
from songgen.cover.velocity_accent import RoleVelocityNet, apply_role_velocity_models


def _build_synthetic_inputs():
    # 4 bars = 8 half-bar slots:
    # Slots 0,1: C major (root=0, tones=(0,4,7)) -> 3rd is E (pc=4)
    #   Slot 0: lead holds E4 (64) for 4 sixteenths (>= 3) -> MUST SKIP harmony_color!
    #   Slot 1: lead holds G4 (67) -> MUST ADD harmony_color E (pc=4)!
    # Slots 2,3: A minor (root=9, tones=(0,3,7)) -> 3rd is C (pc=0), lead holds A4 (69) -> MUST ADD C!
    # Slots 4,5: E5 power chord (root=4, tones=(0,7)) -> no 3rd -> MUST NOT ADD harmony_color!
    # Slots 6,7: None source chord -> fallback to planner_harmony (D minor: idx=14 -> root=2, minor -> 3rd=F pc=5)
    bars = 4
    chords = [
        SourceChord(root=0, tones=(0, 4, 7), bass=0, origin="inferred"),
        SourceChord(root=0, tones=(0, 4, 7), bass=0, origin="inferred"),
        SourceChord(root=9, tones=(0, 3, 7), bass=9, origin="inferred"),
        SourceChord(root=9, tones=(0, 3, 7), bass=9, origin="inferred"),
        SourceChord(root=4, tones=(0, 7), bass=4, origin="inferred"),
        SourceChord(root=4, tones=(0, 7), bass=4, origin="inferred"),
        None,
        None,
    ]
    # PLANNER_CHORDS: 36 entries = root*3 + qual (0=major, 1=minor, 2=power) -> D minor (2,1) = 7
    planner_harmony = np.array([0, 0, 28, 28, 14, 14, 7, 7], dtype=np.int64)
    lead_notes = [
        (0, 64, 4),   # Slot 0: E4 held 4 steps (3rd of C major!)
        (8, 67, 4),   # Slot 1: G4
        (16, 69, 4),  # Slot 2: A4
        (24, 69, 4),  # Slot 3: A4
        (32, 64, 4),  # Slot 4: E4
        (48, 62, 4),  # Slot 6: D4
    ]
    a_notes = [Note("lead", p, pt, d) for p, pt, d in lead_notes]
    for b in range(bars):
        for pos in (0, 4, 8, 12):
            a_notes.append(Note("rhythm", b * 16 + pos, 40, 2))
            a_notes.append(Note("bass", b * 16 + pos, 28, 2))
    levels = np.array([0.6, 0.7, 0.6, 0.7], dtype=float)
    lead_bars = np.array([True, True, True, True], dtype=bool)
    return a_notes, chords, planner_harmony, levels, lead_bars, lead_notes, bars


def test_harmony_color_layer_v1_preserves_backing_and_skips_when_lead_has_third():
    a_notes, chords, planner_harmony, levels, lead_bars, lead_notes, bars = _build_synthetic_inputs()
    leg, rep_l = cb.build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead_notes, "metal", bars,
        harmony_color_mode="legacy", planner_harmony=planner_harmony,
    )
    col, rep_c = cb.build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead_notes, "metal", bars,
        harmony_color_mode="color_layer_v1", planner_harmony=planner_harmony,
    )
    # Legacy has zero harmony_color notes
    assert not any(n.role == "harmony_color" for n in leg)
    # All core roles (lead, rhythm power-chord, bass, drums) are 100% identical
    for role in ("lead", "rhythm", "bass", "drums"):
        assert [n for n in leg if n.role == role] == [n for n in col if n.role == role]

    hc = [n for n in col if n.role == "harmony_color"]
    hc_by_slot = {n.step // 8: n for n in hc}
    # Slot 0 skipped because lead already sounds E4 for 4 sixteenths
    assert 0 not in hc_by_slot
    assert rep_c["harmony_color_skipped_lead_has_3rd"] == 1
    # Slot 1 gets E (pc=4) in A3..G#4 (57..68)
    assert 1 in hc_by_slot and hc_by_slot[1].pitch % 12 == 4 and 57 <= hc_by_slot[1].pitch <= 68
    # Slots 2,3 get C (pc=0) for A minor
    assert 2 in hc_by_slot and hc_by_slot[2].pitch % 12 == 0
    assert 3 in hc_by_slot and hc_by_slot[3].pitch % 12 == 0
    # Slots 4,5 have power chord only -> no 3rd added
    assert 4 not in hc_by_slot and 5 not in hc_by_slot
    # Slots 6,7 had source chord None -> planner_harmony D minor supplies F (pc=5)
    assert 6 in hc_by_slot and hc_by_slot[6].pitch % 12 == 5
    assert 7 in hc_by_slot and hc_by_slot[7].pitch % 12 == 5


def test_role_velocity_models_preserve_all_attacks_pitches_durations_and_lead():
    a_notes, chords, planner_harmony, levels, lead_bars, lead_notes, bars = _build_synthetic_inputs()
    notes, rep = cb.build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead_notes, "metal", bars,
        harmony_color_mode="color_layer_v1", planner_harmony=planner_harmony,
    )
    # Build minimal synthetic source MIDI with variable drum velocities
    src_mid = MidiFile(ticks_per_beat=480)
    t0 = MidiTrack()
    t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0))
    src_mid.tracks.append(t0)
    td = MidiTrack()
    td.name = "drums"
    for idx, v in enumerate([115, 70, 105, 65, 118, 68, 100, 60] * 4):
        td.append(Message("note_on", channel=9, note=36 if idx % 2 == 0 else 38, velocity=v, time=0 if idx == 0 else 120))
        td.append(Message("note_off", channel=9, note=36 if idx % 2 == 0 else 38, velocity=0, time=120))
    src_mid.tracks.append(td)

    lead_key = (0, 0, 0, "lead")
    window_parts = {
        lead_key: lead_notes,
        (1, 9, 0, "drums"): [(i * 2, 36 if i % 2 == 0 else 38, 1) for i in range(32)],
    }
    torch.manual_seed(0)
    models = {"drums": RoleVelocityNet().eval(), "rhythm": RoleVelocityNet().eval()}
    updated, stats = apply_role_velocity_models(
        notes, models, src_mid, window_parts, lead_key, levels, rep["tiers"], 1, bars
    )
    assert len(updated) == len(notes)
    for orig, new in zip(notes, updated):
        assert (orig.role, orig.step, orig.pitch, orig.dur, orig.kind, orig.gate, orig.tick_offset) == (
            new.role, new.step, new.pitch, new.dur, new.kind, new.gate, new.tick_offset
        )
        assert 1 <= new.vel <= 127
        if orig.role not in models:
            assert orig.vel == new.vel
    assert set(stats.keys()) == {"drums", "rhythm"}
    assert stats["drums"]["source_var_vel"] is True
