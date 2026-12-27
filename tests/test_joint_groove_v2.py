"""Unit tests for opt-in Mode E riff-cell ranker (arrangement_joint_groove_v2)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from songgen.cover import cohesive_band as cb
from songgen.cover import joint_cell_ranker as jcr
from songgen.cover import source_aware as sa


def _make_synthetic_inputs(bars: int = 8):
    lead_notes = []
    for b in range(bars):
        for off, pitch in ((0, 64), (4, 67), (8, 69), (12, 67)):
            lead_notes.append((b * 16 + off, pitch, 3))
    a_notes = []
    for b in range(bars):
        for off in (0, 4, 8, 12):
            a_notes.append(sa.Note("rhythm", b * 16 + off, 40, 2, 95))
            a_notes.append(sa.Note("bass", b * 16 + off, 28, 2, 95))
        for off in (0, 8):
            a_notes.append(sa.Note("drums", b * 16 + off, cb.KICK, 0, 105))
    for p, pt, d in lead_notes:
        a_notes.append(sa.Note("lead", p, pt, d, 96))
    chords = [SimpleNamespace(root=4, tones=(0, 3, 7), bass=4) for _ in range(bars * 2)]
    counts = np.array([12.0, 12.0, 12.0, 12.0, 24.0, 24.0, 24.0, 24.0][:bars], dtype=float)
    levels, flat = sa.activity_levels(counts, full_song=True)
    lead_bars = sa.lead_activity(lead_notes, bars)
    return a_notes, chords, levels, flat, lead_bars, lead_notes, counts


def test_section_cell_pool_valid_and_preserves_riff_core():
    for tier in ("low", "mid", "solo", "high"):
        def_a = [(0, "open"), (8, "open"), (12, "open")]
        def_b = [(0, "open"), (8, "sustain"), (12, "open")]
        pool = jcr.generate_section_cell_pool(tier, def_a, def_b)
        assert len(pool) >= 4
        assert pool[0]["is_default"] is True
        assert pool[0]["name"] == "mode_e_default"
        for cand in pool:
            assert jcr._is_valid_2bar_cell(cand["cell_a"], cand["cell_b"])
            # Riff-core preservation: Bar B first half equals Bar A first half
            core_a = sorted((p, k) for p, k in cand["cell_a"] if p < 8)
            core_b = sorted((p, k) for p, k in cand["cell_b"] if p < 8)
            assert core_a == core_b


def test_transition_pool_preserves_first_half():
    base_map = {0: "open", 4: "mute", 6: "open", 8: "sustain", 12: "open"}
    for is_pre in (False, True):
        pool = jcr.generate_transition_turnaround_pool(base_map, is_pre_entry=is_pre, tier="high")
        assert len(pool) >= 4
        assert pool[0]["is_default"] is True
        expected_h1 = {0: "open", 4: "mute", 6: "open"}
        for cand in pool:
            h1 = {p: k for p, k in cand["cell_map"].items() if p < 8}
            assert h1 == expected_h1


def test_per_bar_normalization_and_density_bias_detection():
    # Identical repeated bar pattern across 2 bars vs 8 bars must have IDENTICAL per-bar score
    p8 = np.tile(jcr.TRAIN_BGK_STATE8_PRIOR[None, :], (8 * 16, 1))
    st_bar = np.array([7, 0, 0, 0, 2, 0, 0, 0, 7, 0, 0, 0, 6, 0, 2, 0], dtype=np.int64)
    m2 = jcr.score_bar_sequence([0, 1], [st_bar, st_bar], p8, alpha_prior=0.5)
    m8 = jcr.score_bar_sequence(list(range(8)), [st_bar] * 8, p8, alpha_prior=0.5)
    assert abs(m2["score"] - m8["score"]) < 1e-9
    assert abs(m2["raw_ll_per_bar"] - m8["raw_ll_per_bar"]) < 1e-9

    # Under uniform-prior probs8 (where state 000 = 0.50 is highest), alpha=0.0 has negative density bias
    # (prefers sparse cells over dense cells)!
    sparse_bar = np.zeros(16, dtype=np.int64)
    sparse_bar[0] = 7
    dense_bar = np.array([7, 0, 2, 0, 6, 0, 7, 0, 7, 0, 2, 0, 6, 0, 2, 0], dtype=np.int64)
    cands = [
        {"name": "sparse", "is_default": True, "states_by_bar": [sparse_bar], "metrics": jcr.score_bar_sequence([0], [sparse_bar], p8, alpha_prior=0.0)},
        {"name": "mid", "is_default": False, "states_by_bar": [st_bar], "metrics": jcr.score_bar_sequence([0], [st_bar], p8, alpha_prior=0.0)},
        {"name": "dense", "is_default": False, "states_by_bar": [dense_bar], "metrics": jcr.score_bar_sequence([0], [dense_bar], p8, alpha_prior=0.0)},
    ]
    corr = jcr.compute_density_bias_corr(cands)
    assert corr is not None and corr < -0.9


def test_mode_e_default_unchanged_when_ranker_off():
    a_notes, chords, levels, flat, lead_bars, lead_notes, counts = _make_synthetic_inputs(8)
    notes_orig, rep_orig = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
    )
    notes_off, rep_off = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts, riff_cell_ranker_scope="off",
    )
    assert notes_orig == notes_off
    assert "cell_ranker" not in rep_off
    assert rep_orig["sections"] == rep_off["sections"]


def test_ranker_section_and_transitions_opt_in_and_margin_reversion():
    a_notes, chords, levels, flat, lead_bars, lead_notes, counts = _make_synthetic_inputs(8)
    # Construct sharp probs8 strongly favoring syncopated push on step 6 (state 7) + beat 1/3
    p8 = np.full((8 * 16, 8), 0.02, dtype=np.float64)
    p8[:, 0] = 0.86
    for b in range(8):
        for s in (0, 6, 8):
            p8[b * 16 + s] = 0.01
            p8[b * 16 + s, 7] = 0.93
        p8[b * 16 + 12] = 0.01
        p8[b * 16 + 12, 6] = 0.93
    p8 /= p8.sum(axis=-1, keepdims=True)

    notes_base, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
    )
    notes_sec, rep_sec = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
        riff_cell_ranker_probs8=p8, riff_cell_ranker_scope="section_cells",
        riff_cell_ranker_alpha=0.5, riff_cell_ranker_margin=0.0,
    )
    assert "cell_ranker" in rep_sec
    assert rep_sec["cell_ranker"]["units_evaluated"] >= 1
    # Lead notes must be 100% preserved
    assert [n for n in notes_base if n.role == "lead"] == [n for n in notes_sec if n.role == "lead"]

    # High margin_tau must cleanly revert to Mode E default
    notes_rev, rep_rev = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
        riff_cell_ranker_probs8=p8, riff_cell_ranker_scope="section_cells",
        riff_cell_ranker_alpha=0.5, riff_cell_ranker_margin=10.0,
    )
    assert rep_rev["cell_ranker"]["units_switched_from_default"] == 0
    assert notes_rev == notes_base

    # Transitions-only ablation runs cleanly and preserves lead
    notes_tr, rep_tr = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
        riff_cell_ranker_probs8=p8, riff_cell_ranker_scope="transitions_only",
        riff_cell_ranker_alpha=0.5, riff_cell_ranker_margin=0.0,
    )
    assert "cell_ranker" in rep_tr
    assert rep_tr["cell_ranker"]["scope"] == "transitions_only"
    assert [n for n in notes_base if n.role == "lead"] == [n for n in notes_tr if n.role == "lead"]
