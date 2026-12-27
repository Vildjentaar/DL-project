"""Unit tests for V2b small-edit refiner and blind listening pilot helpers (arrangement_joint_groove_v3)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from songgen.cover import cohesive_band as cb
from songgen.cover import joint_riff_refiner as jrr
from songgen.cover import source_aware as sa


def _synth_inputs(bars: int = 8):
    lead_notes = []
    for b in range(bars):
        if b == 3:
            # Open second-half gap in bar 4 (lead only in first half 0..7)
            lead_notes.extend([(b * 16 + 0, 64, 3), (b * 16 + 4, 67, 3)])
        else:
            for off, pitch in ((0, 64), (4, 67), (8, 69), (12, 67), (14, 64)):
                lead_notes.append((b * 16 + off, pitch, 2))
    a_notes = []
    for b in range(bars):
        for off in (0, 4, 8, 12, 14):
            a_notes.append(sa.Note("rhythm", b * 16 + off, 40, 2, 95))
            a_notes.append(sa.Note("bass", b * 16 + off, 28, 2, 95))
        for off in (0, 8):
            a_notes.append(sa.Note("drums", b * 16 + off, cb.KICK, 0, 105))
    for p, pt, d in lead_notes:
        a_notes.append(sa.Note("lead", p, pt, d, 96))
    chords = [SimpleNamespace(root=4 if (s // 2) % 2 == 0 else 0, tones=(0, 3, 7), bass=4 if (s // 2) % 2 == 0 else 0) for s in range(bars * 2)]
    counts = np.array([12.0, 12.0, 12.0, 12.0, 24.0, 24.0, 24.0, 24.0][:bars], dtype=float)
    levels, flat = sa.activity_levels(counts, full_song=True)
    lead_bars = sa.lead_activity(lead_notes, bars)
    return a_notes, chords, levels, flat, lead_bars, lead_notes, counts


def test_small_edit_pool_always_keeps_v2b_core_and_bounds():
    base_cm = {0: "open", 4: "mute", 6: "mute", 8: "sustain", 12: "open", 14: "mute"}
    # Active lead in second half: NO add_gap_answer permitted, and NO attack inflation permitted!
    pool_busy = jrr.generate_small_edit_pool(
        base_cm,
        bar_idx=3, tier="high", is_pre_entry=False, pre_entry_target_tier=None,
        is_phrase_end=True, mid_bar_chord_change=False, bar_drop=False, bar_rise=False,
        rest_set=set(), next_bar_changes_bass=False,
        lead_h2_steps=6, lead_occ_steps={3 * 16 + 10, 3 * 16 + 12, 3 * 16 + 14},
    )
    assert pool_busy[0]["name"] == "keep_v2b"
    assert pool_busy[0]["is_default"] is True
    base_rhy = pool_busy[0]["rhy_attacks"]
    base_bgk = pool_busy[0]["bgk_attacks"]
    for cand in pool_busy:
        assert {p: k for p, k in cand["cell_map"].items() if p < 8} == {0: "open", 4: "mute", 6: "mute"}
        assert cand["cell_map"][0] == "open" and cand["cell_map"][8] == "sustain"
        assert cand["edit_type"] != "add_gap_answer"
        assert cand["rhy_attacks"] <= base_rhy
        assert cand["bgk_attacks"] <= base_bgk

    # Genuine open gap (lead_h2_steps == 0): add_gap_answer allowed within +1 rhy / +2 bgk bound!
    base_sparse = {0: "open", 4: "mute", 8: "sustain", 12: "open"}
    pool_gap = jrr.generate_small_edit_pool(
        base_sparse,
        bar_idx=3, tier="high", is_pre_entry=False, pre_entry_target_tier=None,
        is_phrase_end=True, mid_bar_chord_change=False, bar_drop=False, bar_rise=False,
        rest_set=set(), next_bar_changes_bass=False,
        lead_h2_steps=0, lead_occ_steps=set(),
    )
    assert any(c["edit_type"] == "add_gap_answer" for c in pool_gap)
    for cand in pool_gap:
        assert cand["rhy_attacks"] <= pool_gap[0]["rhy_attacks"] + 1
        assert cand["bgk_attacks"] <= pool_gap[0]["bgk_attacks"] + 2


def test_rule_vs_joint8_refiner_preserve_lead_and_margin_gate():
    a_notes, chords, levels, flat, lead_bars, lead_notes, counts = _synth_inputs(8)
    notes_a, _ = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
    )
    notes_b, rep_b = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts, riff_cell_ranker_scope="small_edit_rule",
    )
    assert rep_b["cell_ranker"]["scope"] == "small_edit_rule"
    assert [n for n in notes_a if n.role == "lead"] == [n for n in notes_b if n.role == "lead"]

    # High margin gate must revert C cleanly to A (keep_v2b)
    p8 = np.full((8 * 16, 8), 0.125, dtype=np.float64)
    notes_c_rev, rep_c_rev = cb.build_cohesive_mode_e(
        a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 8,
        full_song=True, counts=counts,
        riff_cell_ranker_probs8=p8, riff_cell_ranker_scope="small_edit_joint8",
        riff_cell_ranker_alpha=0.5, riff_cell_ranker_margin=5.0,
    )
    assert rep_c_rev["cell_ranker"]["units_switched_from_default"] == 0
    assert notes_c_rev == notes_a


def test_blind_pilot_decode_and_balanced_order(tmp_path: Path):
    import run_blind_listening_pilot as blp

    # Verify exact 50/50 order balance for even N and <=1 imbalance for odd N
    for n in (2, 4, 6, 5):
        flags = blp._balanced_assignment(n, seed=20261227)
        assert len(flags) == n
        assert abs(sum(flags) - (n - sum(flags))) <= 1

    key = {
        "items": [
            {"excerpt_id": "S1_E1", "composition_id": "S1", "clip_A_role": "control_V2b_ModeE", "clip_B_role": "candidate_B_simple_rule"},
            {"excerpt_id": "S2_E1", "composition_id": "S2", "clip_A_role": "candidate_B_simple_rule", "clip_B_role": "control_V2b_ModeE"},
            {"excerpt_id": "S3_E1", "composition_id": "S3", "clip_A_role": "control_V2b_ModeE", "clip_B_role": "candidate_B_simple_rule"},
            {"excerpt_id": "S4_E1", "composition_id": "S4", "clip_A_role": "control_V2b_ModeE", "clip_B_role": "candidate_B_simple_rule"},
        ]
    }
    key_p = tmp_path / "sealed_blind_key.json"
    key_p.write_text(json.dumps(key), encoding="utf-8")

    sheet_p = tmp_path / "blind_rating_sheet.csv"
    with sheet_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=blp.BLIND_RATING_COLUMNS)
        w.writeheader()
        for ex_id, cid, pref in (("S1_E1", "S1", "A"), ("S2_E1", "S2", "A"), ("S3_E1", "S3", "Tie"), ("S4_E1", "S4", "")):
            row = {c: "" for c in blp.BLIND_RATING_COLUMNS}
            row["excerpt_id"] = ex_id
            row["composition_id"] = cid
            row["primary_pref_completed_metal_arrangement_A_B_Tie"] = pref
            w.writerow(row)

    out = blp.decode_ratings(sheet_p, key_p)
    assert out["unblinded_counts"] == {"control": 1, "candidate": 1, "tie": 1, "unrated": 1}
