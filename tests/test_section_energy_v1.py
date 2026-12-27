"""Unit tests for opt-in section_energy_mode='role_guided_v1' in Mode E."""

from __future__ import annotations

import numpy as np

from songgen.cover import cohesive_band as cb
from songgen.cover.character import SourceChord
from songgen.cover.source_aware import Note


def _make_inputs(counts, *, bars=8, full_song=False, lead_per_bar=2):
    chords = [SourceChord(root=4, tones=(0, 7), bass=4, origin="inferred") for _ in range(bars * 2)]
    counts_arr = np.asarray(counts, dtype=float)
    levels, flat = (np.clip((counts_arr / max(1.0, float(np.median(counts_arr))) - 0.6) / 0.8, 0.0, 1.0), False)
    lead_bars = np.ones(bars, dtype=bool)
    lead_notes = [(b * 16 + (i * 2), 69, 2) for b in range(bars) for i in range(lead_per_bar)]
    a_notes = [Note("lead", p, pt, d) for p, pt, d in lead_notes]
    for b in range(bars):
        for pos in (0, 4, 6, 8, 12, 14):
            a_notes.append(Note("rhythm", b * 16 + pos, 44, 2))
            a_notes.append(Note("bass", b * 16 + pos, 32, 2))
    return a_notes, chords, levels, flat, lead_bars, lead_notes, counts_arr


def test_role_guided_v1_preserves_lead_and_thins_on_source_drops():
    # Bar 3 (idx 2) drops sharply to 40% of median; Bar 6 (idx 5) rises sharply to 150% of median
    counts = [20, 20, 8, 20, 20, 30, 20, 20]
    a_notes, chords, levels, flat, lead_bars, lead_notes, c_arr = _make_inputs(counts, bars=8, full_song=False)
    leg, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=False, counts=c_arr, section_energy_mode="legacy",
    )
    rg, rep = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=False, counts=c_arr, section_energy_mode="role_guided_v1",
    )
    # Lead preserved identically
    assert [n for n in leg if n.role == "lead"] == [n for n in rg if n.role == "lead"]
    # Bar 3 (drop bar) has strictly fewer backing attacks than Bar 6 (rise bar) in role_guided_v1
    def backing_count(notes, bar):
        return len({(n.role, n.step) for n in notes if n.role != "lead" and n.bar == bar})
    assert backing_count(rg, 2) < backing_count(rg, 5)
    # Bar 8 (active full-energy source bar in short window) is NOT artificially collapsed to 3 hits
    assert backing_count(rg, 7) > backing_count(leg, 7)
    assert rep["role_guided_drop_bars"] >= 1
    assert rep["role_guided_rise_bars"] >= 1


def test_role_guided_v1_falls_back_cleanly_when_narrow_band_has_weak_evidence():
    # 16 bars completely flat -> must fall back cleanly to Mode E tiers
    counts = [20] * 16
    a_notes, chords, levels, _, lead_bars, lead_notes, c_arr = _make_inputs(counts, bars=16, full_song=True)
    leg, rep_l = cb.build_cohesive_mode_e(
        a_notes, chords, np.full(16, 0.5), True, lead_bars, lead_notes, "metal", 16,
        full_song=True, counts=c_arr, section_energy_mode="legacy",
    )
    rg, rep_r = cb.build_cohesive_mode_e(
        a_notes, chords, np.full(16, 0.5), True, lead_bars, lead_notes, "metal", 16,
        full_song=True, counts=c_arr, section_energy_mode="role_guided_v1",
    )
    assert rep_l["tiers"] == rep_r["tiers"]
    assert rep_r["section_energy"]["used_role_guided_tiers"] is False
