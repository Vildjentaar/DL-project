"""Opt-in Mode E riff-cell ranker driven by frozen joint8 or matched independent BGK distributions.

Scores valid, playable, riff-core-preserving candidate cells on their exact implied 16th-note
(bass, guitar, kick) state sequence `c = 4*bass + 2*guitar + 1*kick in {0..7}`, normalized per bar
with optional train-only prior centering (`alpha_prior`) to measure and control note-density bias.

Supports two strictly opt-in scopes:
  - `"section_cells"`: re-ranks the 2-bar section riff-cell pool (always including Mode E's
    existing `_extract_2bar_riff_cell` output as candidate 0).
  - `"transitions_only"`: leaves all section cores untouched and re-ranks ONLY second-half
    turnarounds/endings on phrase-end and pre-entry transition bars.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .band_plan import SLOTS, STEPS, STYLES, melody_features
from .joint_groove import BGK_STATE_BITS, BandPlannerV2Joint

# Exact train-only 8-state prior from clean_band_v2 train_labeled_6259 (639,232 fully-observed steps)
# Order: 000, 001, 010, 011, 100, 101, 110, 111 (bit2=bass, bit1=guitar, bit0=kick)
TRAIN_BGK_STATE8_PRIOR = np.array(
    [0.49569, 0.02821, 0.11049, 0.01613, 0.05958, 0.04432, 0.12318, 0.12240],
    dtype=np.float64,
)
TRAIN_BGK_STATE8_PRIOR = TRAIN_BGK_STATE8_PRIOR / TRAIN_BGK_STATE8_PRIOR.sum()

_STATE_BITS_ARR = np.array(BGK_STATE_BITS, dtype=np.int64)  # [8, 3]


def indep_probs3_to_probs8(p_bgk: np.ndarray) -> np.ndarray:
    """Convert independent role probabilities `[..., 3]` (bass, guitar, kick) -> `[..., 8]` product distribution."""
    p = np.clip(np.asarray(p_bgk, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pb, pg, pk = p[..., 0], p[..., 1], p[..., 2]
    out = np.empty((*p.shape[:-1], 8), dtype=np.float64)
    for c, (b, g, k) in enumerate(BGK_STATE_BITS):
        out[..., c] = (pb if b else (1.0 - pb)) * (pg if g else (1.0 - pg)) * (pk if k else (1.0 - pk))
    out /= np.maximum(out.sum(axis=-1, keepdims=True), 1e-12)
    return out


@torch.inference_mode()
def compute_bgk_probs8(
    model,
    notes: Sequence[tuple[int, int, int]],
    bars: int,
    style: str = "unknown",
    *,
    mode: str = "auto",
) -> np.ndarray:
    """Compute overlap-averaged 8-class BGK probabilities `[bars * 16, 8]` aligned with `band_cover.plan()`.

    - For `BandPlannerV2Joint(head_type="joint8")` (when `mode in ("auto", "joint8")`):
      uses true 8-class `softmax(head_logits)`.
    - For `BandPlannerV2Joint(head_type="indep3")` (or `mode == "indep3"`):
      uses matched independent product `P_b * P_g * P_k` from the 3-role independent head.
    - For plain `BandPlannerV2` / `BandPlanner`:
      uses independent product from base `rhythm[:, :, :3, :].sigmoid()`.
    """
    width = SLOTS * STEPS
    slots = bars * 16 // STEPS
    if getattr(model, "conditioned", True):
        last = max(0, slots - SLOTS)
        offsets = sorted(set(range(0, last + 1, SLOTS // 2)) | {last})
    else:
        offsets = list(range(0, slots, SLOTS))

    features = []
    for offset_slot in offsets:
        offset = offset_slot * STEPS
        window = [
            (max(0, pos - offset), pitch, min(pos + duration, offset + width) - max(pos, offset))
            for pos, pitch, duration in notes
            if pos < offset + width and pos + duration > offset
        ]
        features.append(melody_features(window))

    x = torch.from_numpy(np.stack(features))
    tags = torch.full((len(features),), STYLES[style], dtype=torch.long)

    if isinstance(model, BandPlannerV2Joint):
        _chords, _base_g, head_logits = model.forward_all(x, tags)
        if model.head_type == "joint8" and mode in ("auto", "joint8"):
            # head_logits: [W, 16, 8_states, 8_steps] -> [W, 16, 8_steps, 8_states]
            win_p8 = F.softmax(head_logits.float(), dim=2).permute(0, 1, 3, 2).cpu().numpy()
        elif model.head_type == "joint8" and mode == "joint8_indep_marginals":
            # Diagnostic: factorize joint8's own marginals into an independent product
            raw_p8 = F.softmax(head_logits.float(), dim=2).permute(0, 1, 3, 2).cpu().numpy()
            p_b = raw_p8[..., [4, 5, 6, 7]].sum(axis=-1)
            p_g = raw_p8[..., [2, 3, 6, 7]].sum(axis=-1)
            p_k = raw_p8[..., [1, 3, 5, 7]].sum(axis=-1)
            win_p8 = indep_probs3_to_probs8(np.stack([p_b, p_g, p_k], axis=-1))
        else:
            # head_type == "indep3": [W, 16, 3_roles, 8_steps] -> [W, 16, 8_steps, 3_roles]
            p3 = torch.sigmoid(head_logits.float()).permute(0, 1, 3, 2).cpu().numpy()
            win_p8 = indep_probs3_to_probs8(p3)
    else:
        _chords, rhythm = model(x, tags)
        p3 = torch.sigmoid(rhythm[:, :, :3, :].float()).permute(0, 1, 3, 2).cpu().numpy()
        win_p8 = indep_probs3_to_probs8(p3)

    accum = np.zeros((slots, STEPS, 8), dtype=np.float64)
    weights = np.zeros(slots, dtype=np.float64)
    center = (1 + np.minimum(np.arange(SLOTS), np.arange(SLOTS)[::-1])).astype(np.float64)
    for offset, w_p8 in zip(offsets, win_p8):
        count = min(SLOTS, slots - offset)
        target = slice(offset, offset + count)
        w = center[:count]
        accum[target] += w_p8[:count] * w[:, None, None]
        weights[target] += w

    accum /= np.maximum(weights[:, None, None], 1e-12)
    probs8 = accum.reshape(bars * 16, 8)
    probs8 = np.clip(probs8, 1e-6, 1.0)
    probs8 /= probs8.sum(axis=-1, keepdims=True)
    return probs8


def _cell_signature(cell_a: Sequence[tuple[int, str]], cell_b: Sequence[tuple[int, str]]) -> tuple:
    return (tuple(sorted((int(p), str(k)) for p, k in cell_a)), tuple(sorted((int(p), str(k)) for p, k in cell_b)))


def _is_valid_2bar_cell(cell_a: Sequence[tuple[int, str]], cell_b: Sequence[tuple[int, str]]) -> bool:
    """Validate playability, 8th-note grid, Beat-1 anchor, and phrase riff-core preservation."""
    valid_pos = {0, 2, 4, 6, 8, 10, 12, 14}
    valid_kind = {"open", "sustain", "mute"}
    for cell in (cell_a, cell_b):
        if not cell:
            return False
        m = dict(cell)
        if m.get(0) not in ("open", "sustain"):
            return False
        for p, k in cell:
            if p not in valid_pos or k not in valid_kind:
                return False
    # Riff-core preservation: Bar B's opening half (pos < 8) must match Bar A's opening half!
    core_a = sorted((p, k) for p, k in cell_a if p < 8)
    core_b = sorted((p, k) for p, k in cell_b if p < 8)
    return core_a == core_b


def generate_section_cell_pool(
    tier: str,
    default_cell_a: Sequence[tuple[int, str]],
    default_cell_b: Sequence[tuple[int, str]],
) -> list[dict]:
    """Generate a bounded, playable, riff-core-preserving pool of 2-bar section cells.

    Candidate 0 is ALWAYS Mode E's existing `_extract_2bar_riff_cell` output (`mode_e_default`).
    """
    raw_templates: dict[str, list[tuple[str, list[tuple[int, str]], list[tuple[int, str]]]]] = {
        "low": [
            ("low_half_sustain", [(0, "sustain"), (8, "sustain")], [(0, "sustain"), (8, "sustain")]),
            ("low_dotted_push", [(0, "sustain"), (6, "open"), (8, "sustain")], [(0, "sustain"), (6, "open"), (8, "sustain"), (12, "open")]),
            ("low_quarter_pulse", [(0, "open"), (4, "mute"), (8, "sustain")], [(0, "open"), (4, "mute"), (8, "open"), (12, "open")]),
            ("low_bar_push14", [(0, "sustain"), (8, "open"), (14, "mute")], [(0, "sustain"), (8, "sustain"), (12, "open")]),
        ],
        "mid": [
            ("mid_straight_chug", [(0, "open"), (4, "mute"), (8, "open"), (10, "mute"), (12, "open")], [(0, "open"), (4, "mute"), (8, "sustain"), (12, "open")]),
            ("mid_sync_push6", [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (12, "mute")], [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (12, "open")]),
            ("mid_gallop_tail10", [(0, "open"), (4, "mute"), (8, "open"), (10, "open"), (14, "mute")], [(0, "open"), (4, "mute"), (8, "sustain"), (14, "open")]),
            ("mid_spacious_rock", [(0, "open"), (6, "mute"), (8, "open"), (12, "open")], [(0, "open"), (6, "mute"), (8, "sustain"), (12, "open")]),
            ("mid_backbeat_chug", [(0, "open"), (4, "mute"), (6, "mute"), (8, "open"), (12, "open")], [(0, "open"), (4, "mute"), (6, "mute"), (8, "sustain"), (12, "open")]),
        ],
        "solo": [
            ("solo_steady_half", [(0, "open"), (8, "sustain"), (12, "mute")], [(0, "open"), (8, "sustain"), (12, "open")]),
            ("solo_chug_anchor", [(0, "open"), (4, "mute"), (8, "open"), (12, "open")], [(0, "open"), (4, "mute"), (8, "sustain"), (12, "open")]),
            ("solo_push_tail", [(0, "open"), (6, "mute"), (8, "sustain"), (14, "open")], [(0, "open"), (6, "mute"), (8, "sustain"), (12, "open")]),
        ],
        "high": [
            ("high_sync_hook6", [(0, "open"), (4, "mute"), (6, "open"), (8, "open"), (10, "mute"), (12, "open"), (14, "mute")], [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (12, "open"), (14, "mute")]),
            ("high_straight_drive", [(0, "open"), (4, "mute"), (6, "mute"), (8, "open"), (10, "mute"), (12, "open"), (14, "mute")], [(0, "open"), (4, "mute"), (6, "mute"), (8, "sustain"), (12, "open"), (14, "mute")]),
            ("high_offbeat_10", [(0, "open"), (4, "mute"), (6, "mute"), (8, "open"), (10, "open"), (12, "mute"), (14, "mute")], [(0, "open"), (4, "mute"), (6, "mute"), (8, "sustain"), (12, "open"), (14, "mute")]),
            ("high_open_anthem", [(0, "open"), (6, "open"), (8, "open"), (12, "open"), (14, "mute")], [(0, "open"), (6, "open"), (8, "sustain"), (12, "open"), (14, "mute")]),
            ("high_tight_chug", [(0, "open"), (4, "mute"), (6, "mute"), (8, "open"), (10, "mute"), (12, "open")], [(0, "open"), (4, "mute"), (6, "mute"), (8, "sustain"), (12, "open")]),
        ],
    }

    def_a = sorted((int(p), str(k)) for p, k in default_cell_a)
    def_b = sorted((int(p), str(k)) for p, k in default_cell_b)
    pool: list[dict] = [{"name": "mode_e_default", "cell_a": def_a, "cell_b": def_b, "is_default": True}]
    seen = {_cell_signature(def_a, def_b)}

    for name, ca, cb in raw_templates.get(tier, ()):
        sig = _cell_signature(ca, cb)
        if sig in seen or not _is_valid_2bar_cell(ca, cb):
            continue
        seen.add(sig)
        pool.append({"name": name, "cell_a": list(ca), "cell_b": list(cb), "is_default": False})
    return pool


def generate_transition_turnaround_pool(
    default_cell_map: dict[int, str],
    *,
    is_pre_entry: bool,
    tier: str,
) -> list[dict]:
    """Generate valid second-half (`pos >= 8`) turnaround candidates preserving first-half (`pos < 8`) 100%."""
    first_half = {int(p): str(k) for p, k in default_cell_map.items() if p < 8}
    def_h2 = sorted((int(p), str(k)) for p, k in default_cell_map.items() if p >= 8)
    pool: list[dict] = [{"name": "turn_mode_e_default", "cell_map": dict(sorted(default_cell_map.items())), "is_default": True}]
    seen = {tuple(def_h2)}

    if is_pre_entry:
        cands = [
            ("turn_pre_double_push", [(8, "open"), (12, "open"), (14, "open")]),
            ("turn_pre_sustain_push", [(8, "sustain"), (12, "open"), (14, "open")]),
            ("turn_pre_chug_lift", [(8, "open"), (10, "mute"), (12, "open"), (14, "open")]),
            ("turn_pre_stop_pickup", [(8, "sustain"), (14, "open")]),
        ]
    else:
        cands = [
            ("turn_sustain_stop", [(8, "sustain"), (12, "open")]),
            ("turn_sustain_pickup", [(8, "sustain"), (12, "open"), (14, "mute")]),
            ("turn_chug_answer", [(8, "open"), (10, "mute"), (12, "open"), (14, "mute")]),
            ("turn_sync_anticipation", [(8, "sustain"), (10, "mute"), (14, "open")]),
            ("turn_clean_hold", [(8, "sustain")]),
        ]
    for name, h2 in cands:
        key = tuple(sorted(h2))
        if key in seen:
            continue
        seen.add(key)
        merged = dict(first_half)
        for p, k in h2:
            merged[p] = k
        pool.append({"name": name, "cell_map": dict(sorted(merged.items())), "is_default": False})
    return pool


def simulate_bar_bgk_states(
    cell_map: dict[int, str],
    *,
    bar_idx: int,
    tier: str,
    is_final_bar: bool,
    is_pre_entry: bool,
    pre_entry_target_tier: str | None,
    mid_bar_chord_change: bool,
    bar_drop: bool,
    bar_rise: bool,
    rest_set: set[int],
    next_bar_changes_bass: bool,
    is_phrase_end: bool,
) -> tuple[np.ndarray, dict[str, set[int]]]:
    """Exactly mirror Mode E's rhythm, bass, and kick emission for one bar -> 16-step BGK state array `{0..7}`."""
    bar_lo = bar_idx * 16
    bar_attacks = sorted(
        (pos, kind)
        for pos, kind in cell_map.items()
        if ((bar_lo + pos) // 8) not in rest_set
    )
    rhy_pos: set[int] = set()
    bas_pos: set[int] = set()
    kck_pos: set[int] = set()

    if bar_attacks:
        open_accent_positions: list[int] = []
        for pos, kind in bar_attacks:
            rhy_pos.add(pos)
            if kind != "mute":
                open_accent_positions.append(pos)

        # Bass: exact mirror of cohesive_band.py lines 726-745
        bass_positions = sorted(
            set(open_accent_positions)
            | ({0} if (bar_lo // 8) not in rest_set else set())
            | ({8} if mid_bar_chord_change else set())
        )
        if tier == "high" and not is_final_bar:
            for anchor in (4, 12):
                if anchor in cell_map and anchor not in bass_positions and len(bass_positions) < 5:
                    bass_positions.append(anchor)
            bass_positions.sort()
        if (is_phrase_end or is_pre_entry) and not is_final_bar and next_bar_changes_bass:
            if ((bar_lo + 14) // 8) not in rest_set and 14 not in bass_positions:
                bass_positions.append(14)
                bass_positions.sort()
        bas_pos = set(bass_positions)

        # Kick: exact mirror of cohesive_band.py lines 759-818
        if is_final_bar:
            kck_pos = {0}
        else:
            snare_positions = {4, 12}
            kick_positions = {0}
            for pos in open_accent_positions:
                if pos not in snare_positions:
                    kick_positions.add(pos)
            if tier == "low":
                kick_positions = {p for p in kick_positions if p in (0, 8)} or {0}
            elif tier in ("mid", "solo") and len(kick_positions) > 3:
                kick_positions = set(sorted(kick_positions)[:3])
            elif tier == "high":
                if 8 not in kick_positions and 6 not in kick_positions:
                    kick_positions.add(8)
                if len(kick_positions) <= 2 and 10 in cell_map:
                    kick_positions.add(10)

            fill_start = 16
            if is_pre_entry and pre_entry_target_tier is not None:
                fill_start = 8 if (pre_entry_target_tier == "high" and tier in ("low", "mid", "solo")) else 12

            if bar_drop:
                kick_positions = {p for p in kick_positions if p in (0, 8)} or {0}
            elif bar_rise:
                if 8 not in kick_positions and 6 not in kick_positions:
                    kick_positions.add(8)

            for pos in kick_positions:
                if pos < fill_start and ((bar_lo + pos) // 8) not in rest_set:
                    kck_pos.add(pos)
            if fill_start == 8 and ((bar_lo + 8) // 8) not in rest_set:
                kck_pos.add(8)

    states = np.zeros(16, dtype=np.int64)
    for s in range(16):
        b_bit = 1 if s in bas_pos else 0
        g_bit = 1 if s in rhy_pos else 0
        k_bit = 1 if s in kck_pos else 0
        states[s] = 4 * b_bit + 2 * g_bit + k_bit
    return states, {"bass": bas_pos, "rhythm": rhy_pos, "kick": kck_pos}


def score_bar_sequence(
    bar_indices: Sequence[int],
    states_by_bar: Sequence[np.ndarray],
    probs8: np.ndarray,
    *,
    alpha_prior: float = 0.0,
    prior: np.ndarray = TRAIN_BGK_STATE8_PRIOR,
    step_slice: slice = slice(0, 16),
) -> dict[str, float]:
    """Compute per-bar normalized log-prob / prior-centered LLR and attack-density statistics."""
    log_prior = np.log(np.clip(prior, 1e-6, 1.0))
    ll_bars = []
    llr_bars = []
    bgk_att_bars = []
    rhy_att_bars = []
    bas_att_bars = []
    kck_att_bars = []
    all3_bars = []

    for b, st_arr in zip(bar_indices, states_by_bar):
        lo = b * 16
        sub_st = st_arr[step_slice]
        p_win = probs8[lo : lo + 16][step_slice]
        chosen_p = np.clip(p_win[np.arange(len(sub_st)), sub_st], 1e-6, 1.0)
        lp = np.log(chosen_p)
        ll_bars.append(float(lp.mean()))
        llr_bars.append(float((lp - float(alpha_prior) * log_prior[sub_st]).mean()))

        bits = _STATE_BITS_ARR[sub_st]
        bas_att_bars.append(float(bits[:, 0].sum()))
        rhy_att_bars.append(float(bits[:, 1].sum()))
        kck_att_bars.append(float(bits[:, 2].sum()))
        bgk_att_bars.append(float(bits.sum()))
        all3_bars.append(float((sub_st == 7).sum()))

    if not ll_bars:
        return {
            "score": 0.0,
            "raw_ll_per_bar": 0.0,
            "mean_bgk_attacks_per_bar": 0.0,
            "mean_rhy_per_bar": 0.0,
            "mean_bass_per_bar": 0.0,
            "mean_kick_per_bar": 0.0,
            "mean_all3_per_bar": 0.0,
        }
    return {
        "score": float(np.mean(llr_bars)),
        "raw_ll_per_bar": float(np.mean(ll_bars)),
        "mean_bgk_attacks_per_bar": float(np.mean(bgk_att_bars)),
        "mean_rhy_per_bar": float(np.mean(rhy_att_bars)),
        "mean_bass_per_bar": float(np.mean(bas_att_bars)),
        "mean_kick_per_bar": float(np.mean(kck_att_bars)),
        "mean_all3_per_bar": float(np.mean(all3_bars)),
    }


def compute_density_bias_corr(scored_candidates: Sequence[dict]) -> float | None:
    """Pearson correlation between candidate score and candidate total BGK attacks/bar within a pool."""
    if len(scored_candidates) < 2:
        return None
    scores = np.array([c["metrics"]["score"] for c in scored_candidates], dtype=np.float64)
    dens = np.array([c["metrics"]["mean_bgk_attacks_per_bar"] for c in scored_candidates], dtype=np.float64)
    if float(np.std(scores)) <= 1e-12 or float(np.std(dens)) <= 1e-12:
        return None
    return round(float(np.corrcoef(scores, dens)[0, 1]), 4)


def select_best_candidate(
    scored_candidates: Sequence[dict],
    *,
    margin_tau: float = 0.0,
) -> tuple[dict, dict]:
    """Select highest-scoring candidate (ties and below-margin gains revert cleanly to candidate 0 default)."""
    default_cand = scored_candidates[0]
    best_cand = max(scored_candidates, key=lambda c: (round(float(c["metrics"]["score"]), 9), 1 if c["is_default"] else 0))
    margin = float(best_cand["metrics"]["score"]) - float(default_cand["metrics"]["score"])
    if (not best_cand["is_default"]) and (margin < float(margin_tau) - 1e-12):
        chosen = default_cand
        reverted_by_margin = True
    else:
        chosen = best_cand
        reverted_by_margin = False

    # Compare chosen simulated states vs default simulated states to detect downstream neutralization
    bgk_step_diffs_vs_default = int(
        sum(
            int(np.count_nonzero(_STATE_BITS_ARR[s_ch] != _STATE_BITS_ARR[s_df]))
            for s_ch, s_df in zip(chosen["states_by_bar"], default_cand["states_by_bar"])
        )
    )
    info = {
        "chosen_name": chosen["name"],
        "default_name": default_cand["name"],
        "switched_from_default": not chosen["is_default"],
        "reverted_by_margin": reverted_by_margin,
        "best_candidate_name": best_cand["name"],
        "score_default": round(float(default_cand["metrics"]["score"]), 6),
        "score_chosen": round(float(chosen["metrics"]["score"]), 6),
        "score_margin_vs_default": round(margin, 6),
        "default_bgk_attacks_per_bar": round(float(default_cand["metrics"]["mean_bgk_attacks_per_bar"]), 3),
        "chosen_bgk_attacks_per_bar": round(float(chosen["metrics"]["mean_bgk_attacks_per_bar"]), 3),
        "delta_bgk_attacks_per_bar": round(
            float(chosen["metrics"]["mean_bgk_attacks_per_bar"]) - float(default_cand["metrics"]["mean_bgk_attacks_per_bar"]),
            3,
        ),
        "density_bias_corr": compute_density_bias_corr(scored_candidates),
        "effective_bgk_step_diffs_vs_default": bgk_step_diffs_vs_default,
        "pool_size": len(scored_candidates),
        "candidate_scores": [
            {
                "name": c["name"],
                "score": round(float(c["metrics"]["score"]), 6),
                "raw_ll_per_bar": round(float(c["metrics"]["raw_ll_per_bar"]), 6),
                "bgk_attacks_per_bar": round(float(c["metrics"]["mean_bgk_attacks_per_bar"]), 3),
            }
            for c in scored_candidates
        ],
    }
    return chosen, info
