"""Opt-in V2b-Anchored Small-Edit Riff Refiner (arrangement_joint_groove_v3).

Starts ALWAYS from V2b's exact Mode E bar cell (`keep_v2b` is always candidate 0).
Proposes ONLY bounded, small second-half (`pos >= 8`) edits that strictly preserve:
  - the 2-bar riff core (`pos < 8`),
  - Beat 1 (`0`) and Beat 3 (`8`) harmonic anchors,
  - harmony, lead, tempo, and solo behavior.

Admissible edit families:
  1. `keep_v2b`: leave V2b Mode E bar completely unchanged.
  2. `prune_tail_collision`: remove ONE redundant trailing attack (`14`, `10`, or `12`).
  3. `add_gap_answer`: ONLY in a genuine open lead gap (`lead_h2 == 0`), add ONE rhythmic answer/pickup (`14` or `10`).
  4. `shift_pickup`: relocate ONE trailing attack (`14->10`, `12->14`, `10->14`), preserving exact guitar attack count.

Supports two strictly matched selection policies over the EXACT SAME admissible candidate pool:
  - `"rule"` (Condition B): simple deterministic lead-gap / collision rule.
  - `"joint8"` (Condition C): frozen joint8 per-step log-prob/LLR scoring with `margin_tau` gate and ZERO raw-simultaneous-hit bonus.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import joint_cell_ranker as jcr
from .joint_groove import BGK_STATE_BITS

_STATE_BITS_ARR = np.array(BGK_STATE_BITS, dtype=np.int64)


def _cell_key(cm: dict[int, str]) -> tuple[tuple[int, str], ...]:
    return tuple(sorted((int(p), str(k)) for p, k in cm.items()))


def generate_small_edit_pool(
    base_cell_map: dict[int, str],
    *,
    bar_idx: int,
    tier: str,
    is_pre_entry: bool,
    pre_entry_target_tier: str | None,
    is_phrase_end: bool,
    mid_bar_chord_change: bool,
    bar_drop: bool,
    bar_rise: bool,
    rest_set: set[int],
    next_bar_changes_bass: bool,
    lead_h2_steps: int,
    lead_occ_steps: set[int],
) -> list[dict]:
    """Generate the bounded, admissible small-edit pool anchored at `base_cell_map` (`keep_v2b`)."""
    base_cm = dict(sorted((int(p), str(k)) for p, k in base_cell_map.items()))
    base_h1 = {p: k for p, k in base_cm.items() if p < 8}

    base_st, base_pos = jcr.simulate_bar_bgk_states(
        base_cm,
        bar_idx=bar_idx,
        tier=tier,
        is_final_bar=False,
        is_pre_entry=is_pre_entry,
        pre_entry_target_tier=pre_entry_target_tier,
        mid_bar_chord_change=mid_bar_chord_change,
        bar_drop=bar_drop,
        bar_rise=bar_rise,
        rest_set=rest_set,
        next_bar_changes_bass=next_bar_changes_bass,
        is_phrase_end=is_phrase_end,
    )
    base_bits = _STATE_BITS_ARR[base_st]
    base_rhy_n = int(base_bits[:, 1].sum())
    base_bgk_n = int(base_bits.sum())
    base_all3_n = int((base_st == 7).sum())

    pool: list[dict] = [
        {
            "name": "keep_v2b",
            "edit_type": "keep",
            "target_step": None,
            "is_default": True,
            "cell_map": base_cm,
            "states_by_bar": [base_st],
            "rhy_attacks": base_rhy_n,
            "bgk_attacks": base_bgk_n,
            "all3_hits": base_all3_n,
        }
    ]
    seen = {_cell_key(base_cm)}

    raw_proposals: list[tuple[str, str, int, dict[int, str]]] = []
    h2_keys = sorted(p for p in base_cm if p >= 8)

    # 1) Prune a single redundant trailing attack (keep Beat 1 & Beat 3 intact!)
    if 14 in base_cm:
        cm = {p: k for p, k in base_cm.items() if p != 14}
        raw_proposals.append(("prune_step14", "prune_tail_collision", 14, cm))
    if 10 in base_cm:
        cm = {p: k for p, k in base_cm.items() if p != 10}
        raw_proposals.append(("prune_step10", "prune_tail_collision", 10, cm))
    if 12 in base_cm and len(h2_keys) >= 3:
        cm = {p: k for p, k in base_cm.items() if p != 12}
        raw_proposals.append(("prune_step12", "prune_tail_collision", 12, cm))

    # 2) Add ONE rhythmic answer/pickup ONLY in a genuine open lead gap (lead_h2_steps == 0)
    if lead_h2_steps == 0:
        if 14 not in base_cm:
            cm = dict(base_cm)
            cm[14] = "open" if (is_pre_entry or tier == "high") else "mute"
            raw_proposals.append(("add_gap_pickup14", "add_gap_answer", 14, cm))
        if 10 not in base_cm:
            cm = dict(base_cm)
            cm[10] = "mute"
            raw_proposals.append(("add_gap_answer10", "add_gap_answer", 10, cm))
        if 12 not in base_cm:
            cm = dict(base_cm)
            cm[12] = "open"
            raw_proposals.append(("add_gap_answer12", "add_gap_answer", 12, cm))

    # 3) Shift ONE trailing pickup to an adjacent valid 8th-note slot (delta guitar attacks == 0)
    if 14 in base_cm and 10 not in base_cm:
        cm = {p: k for p, k in base_cm.items() if p != 14}
        cm[10] = "mute"
        raw_proposals.append(("shift_14_to_10", "shift_pickup", 10, cm))
    if 12 in base_cm and 14 not in base_cm and not is_pre_entry:
        cm = {p: k for p, k in base_cm.items() if p != 12}
        cm[14] = "open"
        raw_proposals.append(("shift_12_to_14", "shift_pickup", 14, cm))
    if 10 in base_cm and 14 not in base_cm:
        cm = {p: k for p, k in base_cm.items() if p != 10}
        cm[14] = "mute"
        raw_proposals.append(("shift_10_to_14", "shift_pickup", 14, cm))

    for name, etype, tstep, cm_raw in raw_proposals:
        cm = dict(sorted((int(p), str(k)) for p, k in cm_raw.items()))
        key = _cell_key(cm)
        if key in seen:
            continue
        # Hard structural invariants: first half (pos < 8) and Beat 1/3 anchors untouched!
        if {p: k for p, k in cm.items() if p < 8} != base_h1:
            continue
        if cm.get(0) != base_cm.get(0) or cm.get(8) != base_cm.get(8):
            continue

        st_arr, _ = jcr.simulate_bar_bgk_states(
            cm,
            bar_idx=bar_idx,
            tier=tier,
            is_final_bar=False,
            is_pre_entry=is_pre_entry,
            pre_entry_target_tier=pre_entry_target_tier,
            mid_bar_chord_change=mid_bar_chord_change,
            bar_drop=bar_drop,
            bar_rise=bar_rise,
            rest_set=rest_set,
            next_bar_changes_bass=next_bar_changes_bass,
            is_phrase_end=is_phrase_end,
        )
        bits = _STATE_BITS_ARR[st_arr]
        rhy_n = int(bits[:, 1].sum())
        bgk_n = int(bits.sum())
        all3_n = int((st_arr == 7).sum())

        # Hard density & role bounds (NEVER inflate attacks over active lead, NEVER spam joint hits!)
        if lead_h2_steps > 0:
            if rhy_n > base_rhy_n or bgk_n > base_bgk_n or all3_n > base_all3_n:
                continue
        else:
            if rhy_n > base_rhy_n + 1 or bgk_n > base_bgk_n + 2 or all3_n > base_all3_n + 1:
                continue

        # Must actually produce >= 1 BGK step difference from keep_v2b to be a meaningful candidate
        if np.array_equal(st_arr, base_st):
            continue

        seen.add(key)
        pool.append(
            {
                "name": name,
                "edit_type": etype,
                "target_step": tstep,
                "is_default": False,
                "cell_map": cm,
                "states_by_bar": [st_arr],
                "rhy_attacks": rhy_n,
                "bgk_attacks": bgk_n,
                "all3_hits": all3_n,
            }
        )
    return pool


def select_simple_rule_edit(
    pool: Sequence[dict],
    *,
    bar_lo: int,
    lead_h2_steps: int,
    lead_occ_steps: set[int],
    is_pre_entry: bool,
    next_bar_changes_chord: bool,
    tier: str,
) -> tuple[dict, dict]:
    """Condition B: Simple deterministic rule over the EXACT SAME admissible small-edit pool."""
    default_cand = pool[0]
    by_name = {c["name"]: c for c in pool}
    chosen = default_cand
    rule_reason = "keep_v2b"

    # Rule 1: If active lead directly collides with a trailing offbeat attack (14, then 10), prune that single attack!
    if lead_h2_steps > 0:
        if (bar_lo + 14) in lead_occ_steps and "prune_step14" in by_name:
            chosen = by_name["prune_step14"]
            rule_reason = "rule_prune_lead_collision_14"
        elif (bar_lo + 10) in lead_occ_steps and "prune_step10" in by_name:
            chosen = by_name["prune_step10"]
            rule_reason = "rule_prune_lead_collision_10"
    # Rule 2: In a genuine open lead gap (lead_h2 == 0) before a chord change or lift, add ONE clean pickup on 14
    elif lead_h2_steps == 0 and (next_bar_changes_chord or is_pre_entry) and "add_gap_pickup14" in by_name:
        chosen = by_name["add_gap_pickup14"]
        rule_reason = "rule_add_open_gap_pickup14"

    st_ch = chosen["states_by_bar"][0]
    st_df = default_cand["states_by_bar"][0]
    diffs = int(np.count_nonzero(_STATE_BITS_ARR[st_ch] != _STATE_BITS_ARR[st_df]))
    info = {
        "policy": "rule",
        "chosen_name": chosen["name"],
        "edit_type": chosen["edit_type"],
        "reason": rule_reason,
        "switched_from_default": not chosen["is_default"],
        "reverted_by_margin": False,
        "score_margin_vs_default": None,
        "delta_rhy_attacks": int(chosen["rhy_attacks"] - default_cand["rhy_attacks"]),
        "delta_bgk_attacks": int(chosen["bgk_attacks"] - default_cand["bgk_attacks"]),
        "effective_bgk_step_diffs_vs_default": diffs,
        "pool_size": len(pool),
    }
    return chosen, info


def select_joint8_refiner_edit(
    pool: Sequence[dict],
    probs8: np.ndarray,
    *,
    bar_idx: int,
    alpha_prior: float = 0.25,
    margin_tau: float = 0.05,
) -> tuple[dict, dict]:
    """Condition C: Frozen joint8 scoring over the EXACT SAME admissible small-edit pool.

    Strictly normalized over second-half steps (`8..15`), ZERO raw-simultaneous-hit bonus,
    applies edit ONLY when `score(best) - score(keep_v2b) >= margin_tau`.
    """
    scored = []
    for cand in pool:
        m = jcr.score_bar_sequence(
            [bar_idx],
            cand["states_by_bar"],
            probs8,
            alpha_prior=alpha_prior,
            step_slice=slice(8, 16),
        )
        scored.append({**cand, "metrics": m})

    chosen, sel_info = jcr.select_best_candidate(scored, margin_tau=margin_tau)
    default_cand = scored[0]
    info = {
        "policy": "joint8",
        "chosen_name": chosen["name"],
        "edit_type": chosen["edit_type"],
        "reason": (
            f"joint8_margin_pass({sel_info['score_margin_vs_default']:+.4f}>={margin_tau})"
            if sel_info["switched_from_default"]
            else ("joint8_reverted_by_margin" if sel_info["reverted_by_margin"] else "joint8_keep_v2b")
        ),
        "switched_from_default": sel_info["switched_from_default"],
        "reverted_by_margin": sel_info["reverted_by_margin"],
        "best_candidate_name": sel_info["best_candidate_name"],
        "score_default": sel_info["score_default"],
        "score_chosen": sel_info["score_chosen"],
        "score_margin_vs_default": sel_info["score_margin_vs_default"],
        "density_bias_corr": sel_info["density_bias_corr"],
        "delta_rhy_attacks": int(chosen["rhy_attacks"] - default_cand["rhy_attacks"]),
        "delta_bgk_attacks": int(chosen["bgk_attacks"] - default_cand["bgk_attacks"]),
        "effective_bgk_step_diffs_vs_default": sel_info["effective_bgk_step_diffs_vs_default"],
        "pool_size": len(pool),
    }
    return chosen, info
