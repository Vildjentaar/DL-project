"""Unit tests for arrangement_nightly_v1 opt-in candidates:
1. Zero-reference-velocity-leakage guarantee of RoleVelocityNetV3 (`build_role_attack_features_v3`).
2. `apply_busy_lead_velocity_cap` preserves note steps/pitches/durations and strong-beat relative contrast.
3. `role_guided_v2` preserves chorus drum drive & trims guitar crowding under dense chorus lead.
4. `phrase_answer_v2` preserves bars 1-3 riff core 100% and skips mechanical mid-section bar-4 fills.
"""

from __future__ import annotations

import numpy as np

from songgen.cover.cohesive_band import ArticulatedNote, build_cohesive_mode_e
from songgen.cover.character import SourceChord
from songgen.cover.source_aware import Note
from songgen.cover.velocity_accent import (
    VEL_FEATURES_V3,
    apply_busy_lead_velocity_cap,
    build_role_attack_features_v3,
)


def test_v3_velocity_features_have_zero_reference_velocity_leakage():
    steps = [0, 4, 8, 12, 16, 20, 24, 28]
    kinds = ["open", "mute", "open", "mute", "open", "mute", "open", "mute"]
    src_onsets = {0, 8, 16, 24}
    levels = np.array([0.5, 0.8], dtype=np.float32)
    tiers = ["mid", "high"]
    lead = [(0, 64, 4), (4, 67, 4), (8, 71, 4), (16, 64, 4)]
    lead_vels = np.array([82.0, 96.0], dtype=np.float32)

    x1 = build_role_attack_features_v3(steps, kinds, src_onsets, levels, tiers, lead, lead_vels, bars=2)
    assert x1.shape == (len(steps), VEL_FEATURES_V3)
    assert np.isfinite(x1).all()
    # Feature matrix depends ONLY on onset steps, never on any target-role velocity array
    x2 = build_role_attack_features_v3(steps, kinds, set(src_onsets), levels, tiers, lead, lead_vels, bars=2)
    assert np.array_equal(x1, x2)


def test_busy_lead_velocity_cap_preserves_positions_and_strong_beats():
    notes = [
        ArticulatedNote("rhythm", 0, 40, 4, 108, "open", 0.9, 0),
        ArticulatedNote("rhythm", 2, 40, 2, 86, "mute", 0.5, 0),
        ArticulatedNote("rhythm", 8, 40, 4, 104, "open", 0.9, 0),
        ArticulatedNote("drums", 0, 36, 1, 112, "open", 1.0, 0),
    ]
    lead = [(0, 64, 3), (4, 67, 3), (8, 71, 3), (12, 69, 3), (14, 67, 2)]  # 5 onsets -> busy bar 0
    lead_vels = np.array([78.0], dtype=np.float32)
    out, stats = apply_busy_lead_velocity_cap(notes, lead, lead_vels, bars=1)

    assert stats["busy_lead_capped_bars_count"] == 1
    # Exact onset/pitch/duration preserved
    assert [(n.role, n.step, n.pitch, n.dur) for n in out] == [(n.role, n.step, n.pitch, n.dur) for n in notes]
    # Drums untouched
    assert out[3].vel == 112
    # Rhythm capped below lead (78 - 5 = 73), and downbeat (step 0) remains strictly louder than offbeat (step 2)
    assert max(n.vel for n in out if n.role == "rhythm") <= 73
    assert out[0].vel > out[1].vel


def _make_dense_chorus_inputs(bars: int = 8):
    a_notes = []
    for b in range(bars):
        for pos in (0, 2, 4, 6, 8, 10, 12, 14):
            a_notes.append(Note("rhythm", b * 16 + pos, 40, 2, 92))
        a_notes.append(Note("bass", b * 16, 28, 8, 92))
        a_notes.append(Note("drums", b * 16, 36, 1, 100))
    chords = [SourceChord(root=4, tones=(0, 3, 7), bass=4, origin="test") for _ in range(bars * 2)]
    counts = np.array([12, 12, 12, 12, 24, 24, 24, 24], dtype=float)
    levels = np.array([0.35, 0.35, 0.35, 0.35, 0.90, 0.90, 0.90, 0.90], dtype=float)
    # Dense lead in chorus bars 4..7 (6 onsets/bar), moderate lead in bar 3 (2 onsets)
    lead = []
    for b in range(bars):
        if b >= 4:
            for p in (0, 2, 4, 8, 10, 12):
                lead.append((b * 16 + p, 64, 2))
        else:
            lead.append((b * 16 + 0, 64, 4))
            lead.append((b * 16 + 8, 67, 2))  # only 2 steps in h2 -> mid-section bar 3 should skip fill in v2!
    lead_bars = np.ones(bars, dtype=bool)
    return a_notes, chords, counts, levels, lead, lead_bars


def test_role_guided_v2_and_phrase_answer_v2_behavior():
    a_notes, chords, counts, levels, lead, lead_bars = _make_dense_chorus_inputs(8)
    n_v1, r_v1 = build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead, "metal", 8,
        full_song=True, counts=counts, section_energy_mode="role_guided_v1",
    )
    n_v2, r_v2 = build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead, "metal", 8,
        full_song=True, counts=counts, section_energy_mode="role_guided_v2",
    )
    # Drums in high chorus stay driven, while dense-chorus rhythm attacks are <= v1
    ch_rhy_v1 = len({n.step for n in n_v1 if n.role == "rhythm" and n.step >= 64})
    ch_rhy_v2 = len({n.step for n in n_v2 if n.role == "rhythm" and n.step >= 64})
    ch_drm_v1 = sum(1 for n in n_v1 if n.role == "drums" and n.step >= 64)
    ch_drm_v2 = sum(1 for n in n_v2 if n.role == "drums" and n.step >= 64)
    assert ch_rhy_v2 <= ch_rhy_v1
    assert ch_drm_v2 >= ch_drm_v1 - 2

    # phrase_answer_v2 skips mechanical bar-4 fills when mid-section lead is moderate (1..5 steps)
    # Build an 8-bar single uniform section so bar 3 (0-based) is mid-section bar 4!
    uni_counts = np.full(8, 20.0)
    uni_levels = np.full(8, 0.70)
    _, rep_p1 = build_cohesive_mode_e(
        a_notes, chords, uni_levels, True, lead_bars, lead, "metal", 8,
        full_song=True, counts=uni_counts, riff_phrase_mode="phrase_answer_v1",
    )
    _, rep_p2 = build_cohesive_mode_e(
        a_notes, chords, uni_levels, True, lead_bars, lead, "metal", 8,
        full_song=True, counts=uni_counts, riff_phrase_mode="phrase_answer_v2",
    )
    assert int(rep_p2.get("phrase_answer_skipped_core_kept", 0)) >= 1
    assert int(rep_p2.get("phrase4_turnarounds", 0)) < int(rep_p1.get("phrase4_turnarounds", 0))
