"""Mode E2: Multi-cue section contrast, 6-cell musical riff vocabulary, lead-aware guitar answers,
and optional learned RiffCellSelector (Stage 2 & Stage 3 of arrangement_musicality_v2).

Keeps Mode E (cohesive_band.py) and Modes A/B/C/D (source_aware.py) 100% untouched.
Zero song-name rules; all decisions are driven by general musical features.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .band_plan import STEPS
from .prototype import TICKS_PER_BEAT, TICKS_PER_STEP
from .cohesive_band import (
    OPEN_HAT,
    RIDE,
    ArticulatedNote,
    SectionBlock,
    _chord_for_slot,
    write_articulated_notes_midi,
)
from .source_aware import (
    BAR,
    CRASH,
    HAT,
    KICK,
    SLOT,
    SNARE,
    TOM_HIGH,
    TOM_LOW,
    TOM_MID,
    Note,
    _color_tone,
    _role,
)

# ---------------------------------------------------------------------------------------------
# 6-Cell Recognizable 2-Bar Musical Riff Vocabulary + 4 Phrase-Ending Variations
# ---------------------------------------------------------------------------------------------

RIFF_CELLS: dict[int, dict] = {
    0: {
        "name": "sparse_sustain",
        "tier": "low",
        "bar_a": [(0, "sustain"), (8, "sustain")],
        "bar_b": [(0, "sustain"), (8, "sustain"), (12, "open")],
    },
    1: {
        "name": "breathing_half_chug",
        "tier": "low",
        "bar_a": [(0, "sustain"), (6, "mute"), (8, "sustain")],
        "bar_b": [(0, "sustain"), (8, "open"), (12, "mute")],
    },
    2: {
        "name": "mid_syncopated_hook",
        "tier": "mid",
        "bar_a": [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (14, "mute")],
        "bar_b": [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (12, "open")],
    },
    3: {
        "name": "mid_pocket_groove",
        "tier": "mid",
        "bar_a": [(0, "open"), (4, "mute"), (8, "open"), (10, "mute"), (12, "open")],
        "bar_b": [(0, "open"), (4, "mute"), (8, "sustain"), (14, "mute")],
    },
    4: {
        "name": "high_anthem_drive",
        "tier": "high",
        "bar_a": [(0, "open"), (4, "mute"), (6, "mute"), (8, "open"), (10, "mute"), (12, "open"), (14, "mute")],
        "bar_b": [(0, "open"), (4, "mute"), (6, "mute"), (8, "sustain"), (12, "open"), (14, "mute")],
    },
    5: {
        "name": "high_syncopated_riff",
        "tier": "high",
        "bar_a": [(0, "open"), (4, "mute"), (6, "open"), (8, "open"), (12, "mute"), (14, "open")],
        "bar_b": [(0, "open"), (4, "mute"), (6, "open"), (8, "sustain"), (12, "open")],
    },
}

ENDING_VARIATIONS = ("hold_sustain", "rest_breath", "pickup_push", "chord_answer")


def cell_to_8th_profile(cell_id: int) -> np.ndarray:
    """16-dim binary profile of 8th-note attacks across a 2-bar cell (for matching real guitar tracks)."""
    c = RIFF_CELLS[cell_id]
    vec = np.zeros(16, dtype=np.float32)
    for pos, _ in c["bar_a"]:
        vec[min(7, pos // 2)] = 1.0
    for pos, _ in c["bar_b"]:
        vec[8 + min(7, pos // 2)] = 1.0
    return vec


CELL_PROFILES = np.stack([cell_to_8th_profile(i) for i in range(len(RIFF_CELLS))])


# ---------------------------------------------------------------------------------------------
# Small Symbolic Riff-Cell & Ending-Variation Selector Model (Stage 3)
# ---------------------------------------------------------------------------------------------

class RiffCellSelector(nn.Module):
    """Tiny symbolic classifier predicting (riff_cell_id in 0..5, ending_var_id in 0..3)
    from local context: harmony change, lead density/gap, section energy, style, and previous cell."""

    def __init__(self, in_dim: int = 16, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.cell_head = nn.Linear(hidden, len(RIFF_CELLS))
        self.end_head = nn.Linear(hidden, len(ENDING_VARIATIONS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.cell_head(h), self.end_head(h)


def load_riff_selector(checkpoint: Path) -> RiffCellSelector:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RiffCellSelector(in_dim=int(state.get("in_dim", 16)), hidden=int(state.get("hidden", 48)))
    model.load_state_dict(state["state_dict"])
    return model.eval()


def selector_feature_vector(
    *,
    energy_level: float,
    energy_delta: float,
    lead_density_bar: float,
    lead_tail_gap: float,
    harmony_changes_bar: float,
    harmony_repeats: float,
    is_metal: float,
    tier_idx: int,
    prev_cell_id: int,
) -> np.ndarray:
    """16-dim feature vector shared identically between training (clean_band_v2) and inference (Mode E2)."""
    vec = np.zeros(16, dtype=np.float32)
    vec[0] = float(np.clip(energy_level, 0.0, 1.0))
    vec[1] = float(np.clip(energy_delta, -1.0, 1.0))
    vec[2] = float(np.clip(lead_density_bar, 0.0, 1.0))
    vec[3] = float(np.clip(lead_tail_gap, 0.0, 1.0))
    vec[4] = float(np.clip(harmony_changes_bar, 0.0, 1.0))
    vec[5] = float(np.clip(harmony_repeats, 0.0, 1.0))
    vec[6] = float(is_metal)
    vec[7] = 1.0 if tier_idx == 0 else 0.0
    vec[8] = 1.0 if tier_idx == 1 else 0.0
    vec[9] = 1.0 if tier_idx == 2 else 0.0
    if 0 <= prev_cell_id < len(RIFF_CELLS):
        vec[10 + prev_cell_id] = 1.0
    return vec


# ---------------------------------------------------------------------------------------------
# Multi-Cue Section Segmentation (Solving Narrow-Dynamic-Range Flatness like Heart Bars 9-70)
# ---------------------------------------------------------------------------------------------

def compute_multicue_section_energy(
    counts: np.ndarray,
    levels: np.ndarray,
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    bars: int,
    *,
    window_parts: dict | None = None,
    lead_key=None,
    full_song: bool = True,
) -> tuple[np.ndarray, dict]:
    """Combine (1) accompaniment attack count, (2) polyphonic/multi-track density,
    (3) lead activity + pitch register, and (4) 4-bar harmony loop recurrence + chord change rate.
    Falls back cleanly to base `levels` when evidence is weak or flat."""
    counts_arr = np.asarray(counts, dtype=float)
    base_lvl = np.asarray(levels, dtype=float)
    active_mask = counts_arr > 0 if full_song else np.ones(bars, dtype=bool)
    if active_mask.sum() < 8:
        return base_lvl.copy(), {"used_multicue": False, "reason": "short_active_span"}

    def norm_active(arr: np.ndarray) -> np.ndarray:
        vals = arr[active_mask]
        lo, hi = np.quantile(vals, (0.15, 0.85))
        if hi - lo < 1e-6:
            return np.where(active_mask, 0.5, 0.0)
        return np.where(active_mask, np.clip((arr - lo) / (hi - lo), 0.0, 1.0), 0.0)

    # Cue 1: Polyphonic multi-track note density (captures 2nd/3rd guitar, backing vocal, crash/ride layering!)
    poly_counts = counts_arr.copy()
    accent_density = np.zeros(bars, dtype=float)
    if window_parts is not None:
        poly_counts = np.zeros(bars, dtype=float)
        for key, ns in window_parts.items():
            if key == lead_key:
                continue
            for pos, _, _ in ns:
                b = pos // BAR
                if 0 <= b < bars:
                    poly_counts[b] += 1.0
                    if pos % 4 == 0:
                        accent_density[b] += 1.0
    poly_lvl = norm_active(poly_counts)
    accent_lvl = norm_active(accent_density) if accent_density.max() > 0 else base_lvl

    # Cue 2: Lead density & melodic register (choruses typically sit higher & denser than verses)
    lead_on = np.zeros(bars, dtype=float)
    lead_pitch_sum = np.zeros(bars, dtype=float)
    for pos, pitch, _ in lead_notes:
        b = pos // BAR
        if 0 <= b < bars:
            lead_on[b] += 1.0
            lead_pitch_sum[b] += pitch
    lead_bars_with_notes = lead_on > 0
    if lead_bars_with_notes.sum() >= 4:
        mean_p = np.where(lead_bars_with_notes, lead_pitch_sum / np.maximum(1.0, lead_on), np.nan)
        p_med = float(np.nanmedian(mean_p))
        p_lift = np.where(lead_bars_with_notes, np.clip((mean_p - (p_med - 3.0)) / 6.0, 0.0, 1.0), 0.35)
        lead_lvl = 0.55 * norm_active(lead_on) + 0.45 * p_lift
    else:
        lead_lvl = np.full(bars, 0.5, dtype=float)

    # Cue 3: Harmony loop recurrence (4-bar returning progressions often mark choruses) & harmonic rhythm
    bar_sigs = []
    chord_changes = np.zeros(bars, dtype=float)
    for b in range(bars):
        c0 = chords[2 * b] if 2 * b < len(chords) else None
        c1 = chords[2 * b + 1] if 2 * b + 1 < len(chords) else None
        r0 = c0.root if c0 is not None else -1
        r1 = c1.root if c1 is not None else -1
        bar_sigs.append((r0, r1))
        if r0 != r1 and r0 >= 0 and r1 >= 0:
            chord_changes[b] += 1.0
        if b > 0 and bar_sigs[b - 1][1] != r0 and r0 >= 0:
            chord_changes[b] += 1.0
    loop_repeat = np.zeros(bars, dtype=float)
    for b in range(0, max(0, bars - 3)):
        win = tuple(bar_sigs[b : b + 4])
        if all(x == (-1, -1) for x in win):
            continue
        matches = sum(1 for k in range(0, bars - 3) if abs(k - b) >= 4 and tuple(bar_sigs[k : k + 4]) == win)
        if matches > 0:
            for j in range(b, min(bars, b + 4)):
                loop_repeat[j] = max(loop_repeat[j], min(1.0, matches / 2.0))
    harm_lvl = 0.65 * loop_repeat + 0.35 * norm_active(chord_changes)

    # Check if base counts is narrow-band (like Heart): if std/mean < 0.22 on active bars, rely more on multi-cue!
    active_c = counts_arr[active_mask]
    cv = float(np.std(active_c) / max(1e-6, np.mean(active_c)))
    narrow_band = cv < 0.22
    if narrow_band:
        raw_comp = 0.35 * base_lvl + 0.30 * poly_lvl + 0.15 * accent_lvl + 0.12 * lead_lvl + 0.08 * harm_lvl
    else:
        raw_comp = 0.60 * base_lvl + 0.18 * poly_lvl + 0.08 * accent_lvl + 0.08 * lead_lvl + 0.06 * harm_lvl

    # 4-bar phrase-smoothed composite energy so sections shift cleanly on 4-bar phrases (not 1-bar noise)
    smoothed = np.zeros(bars, dtype=float)
    for b in range(bars):
        if not active_mask[b]:
            smoothed[b] = 0.0
            continue
        lo_w, hi_w = max(0, b - 1), min(bars, b + 3)
        nbrs = [raw_comp[k] for k in range(lo_w, hi_w) if active_mask[k]]
        smoothed[b] = float(np.mean(nbrs)) if nbrs else float(raw_comp[b])

    # Re-normalize smoothed composite across active bars only if multi-cue shows genuine spread
    vals = smoothed[active_mask]
    spread = float(np.quantile(vals, 0.85) - np.quantile(vals, 0.15))
    if spread < 0.14:
        # Weak evidence: keep base Mode E energy without forcing artificial contrasts
        return base_lvl.copy(), {"used_multicue": False, "reason": "weak_evidence_preserved_base", "cv": round(cv, 3), "spread": round(spread, 3)}
    q15, q85 = np.quantile(vals, (0.15, 0.85))
    final_comp = np.where(active_mask, np.clip((smoothed - q15) / max(1e-6, q85 - q15), 0.0, 1.0), 0.0)
    return final_comp, {
        "used_multicue": True,
        "narrow_band_source": narrow_band,
        "counts_cv": round(cv, 3),
        "multicue_spread": round(spread, 3),
        "harmony_loop_bars": int(np.sum(loop_repeat > 0)),
    }


def segment_sections_v2(
    comp_levels: np.ndarray,
    counts: np.ndarray,
    flat: bool,
    bars: int,
    *,
    full_song: bool = True,
    solo_window: tuple[int, int] | None = None,
    narrow_band_source: bool = False,
) -> tuple[list[SectionBlock], list[str], list[int]]:
    """Segment bars into stable >=4-bar sections using multi-cue energy (with sparse-bar guard)."""
    counts_arr = np.asarray(counts, dtype=float)
    solo_lo = (solo_window[0] - 1) if solo_window else -1
    solo_hi = (solo_window[1] - 1) if solo_window else -1
    active_vals = counts_arr[counts_arr > 0]
    med_active = float(np.median(active_vals)) if len(active_vals) else 1.0

    raw_tiers: list[str] = []
    for b in range(bars):
        if full_song and counts_arr[b] <= 0:
            raw_tiers.append("silent")
        elif solo_lo <= b < solo_hi:
            raw_tiers.append("solo")
        elif flat:
            raw_tiers.append("mid")
        elif comp_levels[b] < 0.30 and (not full_song or counts_arr[b] < (0.82 if narrow_band_source else 0.72) * med_active):
            raw_tiers.append("low")
        elif comp_levels[b] > (0.64 if narrow_band_source else 0.60):
            raw_tiers.append("high")
        else:
            raw_tiers.append("mid")

    # Absorb <4-bar active islands so sections change on >=4-bar structural boundaries
    tiers = list(raw_tiers)
    changed = True
    while changed:
        changed = False
        runs: list[tuple[int, int, str]] = []
        i = 0
        while i < bars:
            j = i + 1
            while j < bars and tiers[j] == tiers[i]:
                j += 1
            runs.append((i, j, tiers[i]))
            i = j
        for idx, (s, e, t) in enumerate(runs):
            if t in ("silent", "solo") or (e - s) >= 4:
                continue
            left = runs[idx - 1] if idx > 0 and runs[idx - 1][2] not in ("silent", "solo") else None
            right = runs[idx + 1] if idx + 1 < len(runs) and runs[idx + 1][2] not in ("silent", "solo") else None
            rep = None
            if left and right:
                rep = left[2] if left[2] == right[2] else (left[2] if (left[1] - left[0]) >= (right[1] - right[0]) else right[2])
            elif left:
                rep = left[2]
            elif right:
                rep = right[2]
            if rep and rep != t:
                for b in range(s, e):
                    tiers[b] = rep
                changed = True
                break

    blocks: list[SectionBlock] = []
    i = 0
    while i < bars:
        j = i + 1
        while j < bars and tiers[j] == tiers[i]:
            j += 1
        blocks.append(SectionBlock(i, j, tiers[i], float(np.mean(comp_levels[i:j])) if j > i else 0.0))
        i = j

    # Verified section entries (minimum 6 bars apart unless solo boundary so crashes/fills are never automatic every 4 bars)
    rank = {"silent": 0, "low": 1, "mid": 2, "solo": 2, "high": 3}
    entry_bars: list[int] = []
    last_entry = -8
    for idx, blk in enumerate(blocks):
        if blk.tier == "silent":
            continue
        prev_tier = blocks[idx - 1].tier if idx > 0 else "silent"
        is_lift = rank[blk.tier] > rank[prev_tier]
        is_solo_boundary = (blk.tier == "solo") or (prev_tier == "solo" and blk.tier in ("mid", "high"))
        min_gap = 4 if is_solo_boundary else 6
        if (is_lift or is_solo_boundary) and (blk.start_bar - last_entry >= min_gap):
            entry_bars.append(blk.start_bar)
            last_entry = blk.start_bar

    return blocks, tiers, entry_bars


def _choose_section_cell_rule(
    blk: SectionBlock,
    a_notes: list[Note],
    lead_notes: list[tuple[int, int, int]],
) -> int:
    """Rule-based selection of one of the 6 clean 2-bar riff cells using planner + motif syncopation."""
    if blk.tier == "low":
        # Check if planner/lead has moderate activity on off-beats -> breathing_half_chug (1), else sparse_sustain (0)
        n_bars = max(1, blk.end_bar - blk.start_bar)
        lead_in_blk = sum(1 for pos, _, _ in lead_notes if blk.start_bar * BAR <= pos < blk.end_bar * BAR) / n_bars
        return 1 if lead_in_blk >= 2.5 else 0
    if blk.tier == "solo":
        return 3  # Clean pocket groove leaving mid-range breathing room for lead guitar

    # Compute 8th-note syncopation vs straight-beat preference from planner guitar + lead
    g_steps = {n.step for n in a_notes if n.role == "rhythm"}
    l_steps = {pos for pos, _, _ in lead_notes}
    sync_votes = 0.0
    straight_votes = 0.0
    for b in range(blk.start_bar, blk.end_bar):
        base = b * BAR
        sync_votes += sum(0.6 * ((base + p) in g_steps) + 0.4 * ((base + p) in l_steps) for p in (6, 10, 14))
        straight_votes += sum(0.6 * ((base + p) in g_steps) + 0.4 * ((base + p) in l_steps) for p in (4, 8, 12))
    if blk.tier == "mid":
        return 2 if sync_votes >= 0.72 * max(1.0, straight_votes) else 3
    # "high"
    return 5 if sync_votes >= 0.78 * max(1.0, straight_votes) else 4


@torch.inference_mode()
def _choose_section_cell_learned(
    selector: RiffCellSelector,
    blk: SectionBlock,
    comp_levels: np.ndarray,
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    style: str,
    prev_cell_id: int,
) -> tuple[int, str]:
    """Use the trained symbolic RiffCellSelector constrained to the section's compatible energy tier."""
    n_bars = max(1, blk.end_bar - blk.start_bar)
    e_lvl = float(np.mean(comp_levels[blk.start_bar : blk.end_bar]))
    prev_lvl = float(comp_levels[blk.start_bar - 1]) if blk.start_bar > 0 else 0.0
    e_delta = e_lvl - prev_lvl
    lead_in_blk = [n for n in lead_notes if blk.start_bar * BAR <= n[0] < blk.end_bar * BAR]
    lead_dens = min(1.0, (len(lead_in_blk) / n_bars) / 8.0)
    tail_empty = sum(1 for b in range(blk.start_bar, blk.end_bar) if not any(b * BAR + 8 <= p < (b + 1) * BAR for p, _, _ in lead_in_blk)) / n_bars
    ch_changes = sum(
        1 for b in range(blk.start_bar, blk.end_bar)
        if 2 * b + 1 < len(chords) and chords[2 * b] is not None and chords[2 * b + 1] is not None and chords[2 * b].root != chords[2 * b + 1].root
    ) / n_bars
    tier_idx = 0 if blk.tier == "low" else (2 if blk.tier == "high" else 1)
    feat = selector_feature_vector(
        energy_level=e_lvl,
        energy_delta=e_delta,
        lead_density_bar=lead_dens,
        lead_tail_gap=tail_empty,
        harmony_changes_bar=ch_changes,
        harmony_repeats=1.0 if blk.tier == "high" else 0.5,
        is_metal=1.0 if style == "metal" else 0.0,
        tier_idx=tier_idx,
        prev_cell_id=prev_cell_id,
    )
    c_logits, e_logits = selector(torch.from_numpy(feat).unsqueeze(0))
    c_probs = c_logits[0].numpy()
    # Restrict cell candidates to the section's tier (keeps section contrast faithful while learning riff choice!)
    allowed = [0, 1] if blk.tier == "low" else ([3] if blk.tier == "solo" else ([2, 3] if blk.tier == "mid" else [4, 5]))
    best_cell = max(allowed, key=lambda cid: float(c_probs[cid]))
    best_end = ENDING_VARIATIONS[int(torch.argmax(e_logits[0]).item())]
    return best_cell, best_end


@torch.inference_mode()
def _choose_bar_ending_learned(
    selector: RiffCellSelector,
    b: int,
    blk: SectionBlock,
    comp_levels: np.ndarray,
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    style: str,
    prev_cell_id: int,
) -> str:
    """Query RiffCellSelector on a single 4th-bar phrase ending to pick (hold_sustain|rest_breath|pickup_push|chord_answer)."""
    e_lvl = float(comp_levels[b])
    prev_lvl = float(comp_levels[b - 1]) if b > 0 else e_lvl
    e_delta = e_lvl - prev_lvl
    bar_lead = [n for n in lead_notes if b * BAR <= n[0] < (b + 1) * BAR]
    lead_dens = min(1.0, len(bar_lead) / 8.0)
    lead_tail_gap = 1.0 if not any(b * BAR + 8 <= p < (b + 1) * BAR for p, _, _ in bar_lead) else 0.0
    ch_ch = 1.0 if (2 * b + 1 < len(chords) and chords[2 * b] is not None and chords[2 * b + 1] is not None and chords[2 * b].root != chords[2 * b + 1].root) else 0.0
    tier_idx = 0 if blk.tier == "low" else (2 if blk.tier == "high" else 1)
    feat = selector_feature_vector(
        energy_level=e_lvl,
        energy_delta=e_delta,
        lead_density_bar=lead_dens,
        lead_tail_gap=lead_tail_gap,
        harmony_changes_bar=ch_ch,
        harmony_repeats=1.0 if blk.tier == "high" else 0.5,
        is_metal=1.0 if style == "metal" else 0.0,
        tier_idx=tier_idx,
        prev_cell_id=prev_cell_id,
    )
    _, e_logits = selector(torch.from_numpy(feat).unsqueeze(0))
    return ENDING_VARIATIONS[int(torch.argmax(e_logits[0]).item())]


def build_cohesive_mode_e2(
    a_notes: list[Note],
    chords: list,
    levels: np.ndarray,
    flat: bool,
    lead_bars: np.ndarray,
    lead_notes: list[tuple[int, int, int]],
    style: str,
    bars: int,
    *,
    full_song: bool = True,
    counts: np.ndarray | None = None,
    rests: set[int] | tuple[int, ...] = (),
    solo_notes: list | tuple = (),
    solo_window: tuple[int, int] | None = None,
    window_parts: dict | None = None,
    lead_key=None,
    riff_selector: RiffCellSelector | None = None,
    selector_scope: str = "all",
) -> tuple[list[ArticulatedNote], dict]:
    """Construct Mode E2 arrangement (multi-cue sections, 6-cell riff vocabulary, lead-aware guitar answers)."""
    rest_set = set(rests)
    counts_arr = np.asarray(counts, dtype=float) if counts is not None else np.ones(bars, dtype=float)
    comp_levels, mc_info = compute_multicue_section_energy(
        counts_arr, levels, lead_notes, chords, bars,
        window_parts=window_parts, lead_key=lead_key, full_song=full_song,
    )
    blocks, tiers, entry_bars = segment_sections_v2(
        comp_levels, counts_arr, flat, bars,
        full_song=full_song, solo_window=solo_window,
        narrow_band_source=bool(mc_info.get("narrow_band_source", False)),
    )
    entry_set = set(entry_bars)
    pre_entry_bars = {e - 1: e for e in entry_bars if e - 1 >= 0 and tiers[e - 1] != "silent"}

    planner_g_by_slot: dict[int, list[Note]] = defaultdict(list)
    for n in _role(a_notes, "rhythm"):
        planner_g_by_slot[n.step // SLOT].append(n)

    # Pre-index lead onset density per half-bar so guitar answers shorten when lead is busy and open in lead gaps!
    lead_slot_count = np.zeros(bars * 2, dtype=int)
    for pos, _, _ in lead_notes:
        s = pos // SLOT
        if 0 <= s < bars * 2:
            lead_slot_count[s] += 1

    active_bars = [i for i in range(bars) if tiers[i] != "silent"]
    last_active_bar = active_bars[-1] if active_bars else (bars - 1)
    med_active = float(np.median(counts_arr[active_bars])) if active_bars else 1.0
    sparse_final_cadence = bool(full_song and active_bars and counts_arr[last_active_bar] < 0.40 * med_active)

    out_notes: list[ArticulatedNote] = [
        ArticulatedNote(n.role, n.step, n.pitch, n.dur, n.vel, "normal", 1.0, 0)
        for n in a_notes
        if n.role == "lead"
    ]

    report: dict[str, object] = defaultdict(int)
    section_summary = []
    selector_interventions: list[dict] = []
    prev_cell_id = -1

    for blk in blocks:
        if blk.tier == "silent":
            continue
        rule_ending_default = "pickup_push" if blk.tier == "high" else ("chord_answer" if blk.tier == "mid" else "hold_sustain")
        if riff_selector is not None and selector_scope == "all":
            cell_id, preferred_ending = _choose_section_cell_learned(
                riff_selector, blk, comp_levels, lead_notes, chords, style, prev_cell_id
            )
        else:
            cell_id = _choose_section_cell_rule(blk, a_notes, lead_notes)
            preferred_ending = rule_ending_default
        prev_cell_id = cell_id
        cell = RIFF_CELLS[cell_id]
        section_summary.append({
            "bars_one_based": [blk.start_bar + 1, blk.end_bar],
            "tier": blk.tier,
            "cell_id": cell_id,
            "cell_name": cell["name"],
            "preferred_ending": preferred_ending,
            "selector_scope": selector_scope if riff_selector is not None else "none",
        })

        for b in range(blk.start_bar, blk.end_bar):
            bar_lo = b * BAR
            rel = b - blk.start_bar
            is_phrase_end = (rel % 4 == 3) or (b == blk.end_bar - 1)
            is_pre_entry = b in pre_entry_bars
            is_final_bar = (b == last_active_bar) and (sparse_final_cadence or b == bars - 1)
            lvl = float(comp_levels[b])
            lead_tail_busy = int(lead_slot_count[2 * b + 1]) >= 2
            lead_tail_gap = int(lead_slot_count[2 * b + 1]) == 0
            lead_on = bool(lead_bars[b])

            slot0, slot1 = 2 * b, 2 * b + 1
            r0, tones0, b_pc0 = _chord_for_slot(chords, planner_g_by_slot, slot0)
            r1, tones1, b_pc1 = _chord_for_slot(chords, planner_g_by_slot, slot1)
            mid_bar_chord_change = (r0, tones0) != (r1, tones1) and (slot1 not in rest_set)

            cell_map = dict(cell["bar_a"] if rel % 2 == 0 else cell["bar_b"])
            ending_applied = None

            if is_final_bar:
                cell_map = {0: "sustain"}
            else:
                if mid_bar_chord_change and cell_map.get(8) not in ("open", "sustain"):
                    cell_map[8] = "open"

                # Lead-aware shortening: when lead/vocal is dense in Beat 3-4, trim extra mute clutter in steps 10..14
                if lead_tail_busy and blk.tier in ("low", "mid") and not is_pre_entry:
                    for p in [k for k in list(cell_map) if k in (10, 14) and cell_map[k] == "mute"]:
                        del cell_map[p]
                    if 8 in cell_map:
                        cell_map[8] = "sustain"
                    report["lead_busy_answers_shortened"] = int(report["lead_busy_answers_shortened"]) + 1

                if is_pre_entry and blk.tier == "solo":
                    # Solo Bar 4: keep Beats 1-3 spacious under solo climax, Beat-4 pickup into band entry
                    for p in [k for k in list(cell_map) if k >= 8]:
                        del cell_map[p]
                    cell_map[8] = "sustain"
                    cell_map[12] = "mute"
                    cell_map[14] = "open"
                    ending_applied = "solo_exit_pickup"
                    report["solo_exit_pickups"] = int(report["solo_exit_pickups"]) + 1
                elif is_pre_entry:
                    for p in [k for k in list(cell_map) if k >= 12]:
                        del cell_map[p]
                    cell_map[12] = "open"
                    cell_map[14] = "open"
                    ending_applied = "transition_push"
                    report["transition_pushes"] = int(report["transition_pushes"]) + 1
                elif is_phrase_end and blk.tier in ("mid", "high"):
                    # Apply clean 4th-bar musical variation (rest_breath, hold_sustain, pickup_push, or chord_answer)
                    bar_ending_choice = preferred_ending
                    if riff_selector is not None and selector_scope == "phrase_endings":
                        bar_ending_choice = _choose_bar_ending_learned(
                            riff_selector, b, blk, comp_levels, lead_notes, chords, style, cell_id
                        )
                        selector_interventions.append({
                            "bar": b + 1,
                            "tier": blk.tier,
                            "rule_ending": rule_ending_default,
                            "learned_ending": bar_ending_choice,
                            "changed_from_rule": bar_ending_choice != rule_ending_default,
                        })
                    next_changes_tier = (b + 1 < bars and tiers[b + 1] != tiers[b])
                    if bar_ending_choice == "rest_breath" and (lead_tail_gap or next_changes_tier):
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        cell_map[8] = "open"  # Hits Beat 3 and rests Beat 4!
                        ending_applied = "rest_breath"
                    elif bar_ending_choice == "hold_sustain" or lead_tail_busy:
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        cell_map[8] = "sustain"
                        ending_applied = "hold_sustain"
                    elif bar_ending_choice == "chord_answer" and lead_tail_gap:
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        cell_map[8] = "open"
                        cell_map[10] = "open"
                        cell_map[12] = "sustain"
                        ending_applied = "chord_answer"
                    else:
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        cell_map[8] = "sustain"
                        cell_map[12] = "open"
                        if b + 1 < bars and tiers[b + 1] != "silent":
                            nxt_r, _, _ = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
                            if nxt_r != r1:
                                cell_map[14] = "mute"
                        ending_applied = "pickup_push"
                    report[f"ending_{ending_applied}"] = int(report[f"ending_{ending_applied}"]) + 1

            bar_attacks = sorted(
                (pos, kind)
                for pos, kind in cell_map.items()
                if ((bar_lo + pos) // SLOT) not in rest_set
            )
            if not bar_attacks:
                continue

            # --- 1. RHYTHM GUITAR (Warm playable register E2..E3 root, smooth sustain vs tight palm-mute) ---
            base_vel = int(round(66 + 30 * lvl)) - (7 if lead_on and blk.tier != "high" else 0) - (8 if blk.tier == "solo" else 0)
            open_accent_positions: list[int] = []

            for idx_a, (pos, kind) in enumerate(bar_attacks):
                step = bar_lo + pos
                nxt_pos = bar_attacks[idx_a + 1][0] if idx_a + 1 < len(bar_attacks) else (11 if ending_applied == "rest_breath" and pos == 8 else BAR)
                if pos < 8 < nxt_pos and mid_bar_chord_change:
                    nxt_pos = 8
                span = max(1, nxt_pos - pos)
                root_pc, tones, _ = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                # Keep guitar root strictly in warm low-mid metal range E2..D#3 (40..51) so top octave stays <= 63 (D#4)!
                g_root = 40 + (root_pc - 40) % 12

                beat_bonus = 9 if pos == 0 else 6 if pos == 8 else 4 if pos in (6, 12) else 0
                if kind == "mute":
                    dur = min(2, span)
                    gate = 0.68 if dur == 2 else 0.80
                    vel = int(np.clip(base_vel - 8 + (3 if pos % 4 == 0 else 0), 46, 94))
                    out_notes.append(ArticulatedNote("rhythm", step, g_root, dur, vel, "mute", gate, 0))
                    if 7 in tones:
                        out_notes.append(ArticulatedNote("rhythm", step, g_root + 7, dur, max(40, vel - 12), "mute", gate, 2))
                    report["guitar_mute_hits"] = int(report["guitar_mute_hits"]) + 1
                else:
                    open_accent_positions.append(pos)
                    dur = (12 if is_final_bar else span) if kind == "sustain" else min(span, 6 if blk.tier == "low" else 4)
                    gate = 0.96
                    vel = int(np.clip(base_vel + beat_bonus + (5 if kind == "sustain" else 4) - (4 if lead_tail_busy and pos >= 8 else 0), 54, 114))
                    if style == "metal":
                        voicing = (0, 7, 12) if 7 in tones else (*tones[:2], 12)
                        # In low sustained bars when lead is quiet, let warm 3rd/10th colour ring (capped <= 64)
                        col = _color_tone(chords[step // SLOT]) if (step // SLOT) < len(chords) and chords[step // SLOT] is not None else None
                        if blk.tier == "low" and kind == "sustain" and col is not None and dur >= 6 and (g_root + 12 + col) <= 64:
                            voicing = (0, 7, 12, 12 + col)
                    else:
                        voicing = tones
                    for s_idx, interval in enumerate(voicing):
                        out_notes.append(
                            ArticulatedNote(
                                "rhythm",
                                step,
                                g_root + interval,
                                dur,
                                max(46, vel - 3 * s_idx),
                                kind,
                                gate,
                                5 * s_idx,
                            )
                        )
                    report[f"guitar_{kind}_hits"] = int(report[f"guitar_{kind}_hits"]) + 1

            # --- 2. BASS (Locked to Guitar Open/Sustain Accents + Chord Downbeats) ---
            bass_positions = sorted(
                set(open_accent_positions)
                | ({0} if (bar_lo // SLOT) not in rest_set else set())
                | ({8} if mid_bar_chord_change else set())
            )
            if blk.tier == "high" and not is_final_bar and ending_applied != "rest_breath":
                for anchor in (4, 12):
                    if anchor in cell_map and anchor not in bass_positions and len(bass_positions) < 5:
                        bass_positions.append(anchor)
                bass_positions.sort()

            approach_pitch: int | None = None
            if (is_phrase_end or is_pre_entry) and not is_final_bar and ending_applied != "rest_breath" and (b + 1 < bars) and tiers[b + 1] != "silent":
                _, _, nxt_b_pc = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
                if nxt_b_pc != b_pc1 and ((bar_lo + 14) // SLOT) not in rest_set:
                    target_b = 28 + (nxt_b_pc - 28) % 12
                    cur_b = 28 + (b_pc1 - 28) % 12
                    if target_b != cur_b:
                        step_dir = 1 if target_b > cur_b else -1
                        approach_pitch = int(np.clip(target_b - (2 if abs(target_b - cur_b) >= 3 else 1) * step_dir, 28, 47))
                        if 14 not in bass_positions:
                            bass_positions.append(14)
                            bass_positions.sort()
                        report["bass_turnaround_approaches"] = int(report["bass_turnaround_approaches"]) + 1

            for idx_b, pos in enumerate(bass_positions):
                step = bar_lo + pos
                nxt_pos = bass_positions[idx_b + 1] if idx_b + 1 < len(bass_positions) else (11 if ending_applied == "rest_breath" and pos == 8 else BAR)
                if pos < 8 < nxt_pos and mid_bar_chord_change:
                    nxt_pos = 8
                dur = 12 if (is_final_bar and pos == 0) else max(1, nxt_pos - pos)
                root_pc, _, bass_pc = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                use_pc = bass_pc if pos in (0, 8) else root_pc
                b_pitch = approach_pitch if (pos == 14 and approach_pitch is not None) else (28 + (use_pc - 28) % 12)
                is_primary = pos in open_accent_positions
                b_vel = int(np.clip(base_vel + (8 if pos == 0 else 5 if pos == 8 else 3 if is_primary else -5), 52, 114))
                out_notes.append(ArticulatedNote("bass", step, b_pitch, dur, b_vel, "open" if is_primary else "mute", 0.92, 0))

            # --- 3. DRUMS (Preserve Mode E's Natural Groove + Kick-Riff Lock + Verified Transitions Only) ---
            if is_final_bar:
                out_notes.append(ArticulatedNote("drums", bar_lo, KICK, 0, 112, "open", 1.0, 0))
                out_notes.append(ArticulatedNote("drums", bar_lo, CRASH, 0, 114, "open", 1.0, 0))
                report["section_crashes"] = int(report["section_crashes"]) + 1
                continue

            snare_positions = {4, 12} if ending_applied != "rest_breath" else {4}
            kick_positions = {0}
            for pos in open_accent_positions:
                if pos not in snare_positions and (ending_applied != "rest_breath" or pos <= 8):
                    kick_positions.add(pos)
            if blk.tier == "low":
                kick_positions = {p for p in kick_positions if p in (0, 8)} or {0}
            elif blk.tier in ("mid", "solo") and len(kick_positions) > 3:
                kick_positions = set(sorted(kick_positions)[:3])
            elif blk.tier == "high" and ending_applied != "rest_breath":
                if 8 not in kick_positions and 6 not in kick_positions:
                    kick_positions.add(8)
                if len(kick_positions) <= 2 and 10 in cell_map:
                    kick_positions.add(10)

            fill_start = 16
            if is_pre_entry:
                target_tier = tiers[pre_entry_bars[b]]
                fill_start = 8 if (target_tier == "high" and blk.tier in ("low", "mid", "solo")) else 12

            has_entry_crash = (b in entry_set) or (b == active_bars[0])
            if has_entry_crash and (bar_lo // SLOT) not in rest_set:
                out_notes.append(ArticulatedNote("drums", bar_lo, CRASH, 0, 112, "open", 1.0, 0))
                report["section_crashes"] = int(report["section_crashes"]) + 1

            if blk.tier == "low":
                cym_cls, cym_steps = HAT, [0, 4, 8, 12]
            elif blk.tier == "mid":
                cym_cls, cym_steps = HAT, [0, 2, 4, 6, 8, 10, 12, 14]
            elif blk.tier == "solo":
                cym_cls, cym_steps = RIDE, [0, 2, 4, 6, 8, 10, 12, 14]
            else:
                cym_cls, cym_steps = OPEN_HAT, [0, 4, 8, 12]

            for pos in cym_steps:
                if pos >= fill_start or (pos == 0 and has_entry_crash) or (ending_applied == "rest_breath" and pos >= 12):
                    continue
                step = bar_lo + pos
                if (step // SLOT) in rest_set:
                    continue
                c_vel = int(np.clip(base_vel - (6 if blk.tier == "solo" else 2) + (6 if pos % 4 == 0 else -7), 44, 104))
                out_notes.append(ArticulatedNote("drums", step, cym_cls, 0, c_vel, "normal", 1.0, 0))

            for pos in sorted(kick_positions):
                if pos >= fill_start:
                    continue
                step = bar_lo + pos
                if (step // SLOT) not in rest_set:
                    k_vel = int(np.clip(base_vel + 10 + (6 if pos == 0 else 2), 68, 118))
                    out_notes.append(ArticulatedNote("drums", step, KICK, 0, k_vel, "open", 1.0, 0))

            for pos in sorted(snare_positions):
                if pos >= fill_start:
                    continue
                step = bar_lo + pos
                if (step // SLOT) not in rest_set:
                    s_vel = int(np.clip(base_vel + (6 if blk.tier == "low" else 14), 64, 120))
                    out_notes.append(ArticulatedNote("drums", step, SNARE, 0, s_vel, "open", 1.0, 0))

            if fill_start < 16:
                if fill_start == 8:
                    fill_pattern = [(8, KICK, 106), (8, SNARE, 104), (10, SNARE, 100), (12, TOM_HIGH, 106), (13, TOM_HIGH, 98), (14, TOM_MID, 108), (15, TOM_LOW, 112)]
                else:
                    fill_pattern = [(12, SNARE, 106), (14, TOM_MID, 108), (15, TOM_LOW, 112)]
                for pos, d_cls, f_vel in fill_pattern:
                    step = bar_lo + pos
                    if (step // SLOT) not in rest_set:
                        out_notes.append(ArticulatedNote("drums", step, d_cls, 0, f_vel, "open", 1.0, 0))
                report["transition_fills"] = int(report["transition_fills"]) + 1

    for sn in solo_notes:
        if isinstance(sn, ArticulatedNote):
            out_notes.append(sn)
        else:
            out_notes.append(ArticulatedNote(sn.role, sn.step, sn.pitch, sn.dur, sn.vel, "solo", 0.95, 0))
    if solo_notes:
        report["solo_notes_added"] = len(solo_notes)

    report["multicue_section_info"] = mc_info
    report["sections"] = section_summary
    report["entry_bars_one_based"] = [b + 1 for b in entry_bars]
    report["tiers"] = tiers
    report["riff_selector_used"] = riff_selector is not None
    report["riff_selector_scope"] = selector_scope if riff_selector is not None else "none"
    report["selector_interventions"] = selector_interventions
    return out_notes, dict(report)


# ---------------------------------------------------------------------------------------------
# Stage 4: Expressive Motif-Driven Solo & Short Answer Fallback (Zero One-Size-Fits-All Template!)
# ---------------------------------------------------------------------------------------------

def find_short_guitar_answer_window(
    lead_notes: list[tuple[int, int, int]],
    counts: np.ndarray,
    bars: int,
    answer_bars: int = 2,
) -> tuple[int, int] | None:
    """When no >=4-bar silent-lead gap exists, find a genuine 2-bar internal vocal breath for a short guitar answer."""
    lead_on = np.zeros(bars, dtype=int)
    for pos, _, _ in lead_notes:
        if 0 <= pos < bars * BAR:
            lead_on[pos // BAR] += 1
    cands = []
    b = 0
    while b < bars:
        if counts[b] > 0 and lead_on[b] == 0:
            s = b
            while b < bars and counts[b] > 0 and lead_on[b] == 0:
                b += 1
            if b - s >= answer_bars and s > 0 and b < bars and any(lead_on[:s]) and any(lead_on[b:]):
                cands.append((b - s, -abs((s + answer_bars / 2) - bars * 0.5), s))
        else:
            b += 1
    if not cands:
        return None
    _, _, first = max(cands)
    return (first + 1, first + 1 + answer_bars)


def build_melodic_solo_v2(
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    first_bar_one_based: int,
    solo_bars: int = 4,
) -> tuple[list[ArticulatedNote], dict[str, list[tuple[int, int]]]]:
    """Stage 4: Natural, song-adapted solo (or 2-bar short answer) derived from the actual source lead motif.

    Unlike fixed-step templates:
    - Extracts the actual rhythmic onset pattern and interval contour from the song's preceding vocal motif
      (so Heart gets Heart's syncopated descending/arching motif; Tubthumping gets Tubthumping's rhythm!).
    - Leaves generous rests/breaths between Call, Response, and Resolution so the listener hears phrasing.
    - Uses bend, slide, and delayed vibrato ONLY on the 2-3 expressive peak/resolution notes where they serve a musical role.
    - Never forces a 4-bar solo when only a 2-bar gap exists (`solo_bars=2` produces a concise call->resolution answer).
    """
    start_step = (first_bar_one_based - 1) * BAR
    end_step = start_step + solo_bars * BAR

    def chord_at(step: int) -> tuple[int, tuple[int, ...]]:
        slot = min(len(chords) - 1, max(0, step // SLOT))
        c = chords[slot] if slot < len(chords) else None
        if c is not None:
            return int(c.root), tuple(c.tones)
        for d in range(1, max(2, len(chords))):
            for k in (slot - d, slot + d):
                if 0 <= k < len(chords) and chords[k] is not None:
                    return int(chords[k].root), tuple(chords[k].tones)
        return 0, (0, 4, 7)

    def core_chord_tones(step: int, lo: int = 62, hi: int = 79) -> list[int]:
        root, tones = chord_at(step)
        core = tuple(t for t in tones if t in (0, 3, 4, 7)) or tones
        out = [p for p in range(lo, hi + 1) if (p - root) % 12 in core]
        if out:
            return out
        roots = [p for p in range(lo, hi + 1) if (p - root) % 12 == 0]
        if roots:
            return roots
        wide_lo, wide_hi = min(lo, 60), max(hi, 79)
        wide = [p for p in range(wide_lo, wide_hi + 1) if (p - root) % 12 in core]
        return wide or [p for p in range(wide_lo, wide_hi + 1) if (p - root) % 12 == 0] or [max(lo, min(hi, 64))]

    # Build local 7-note scale from solo-window harmony + preceding lead pitches
    pc_w = np.zeros(12, dtype=float)
    for slot in range(start_step // SLOT, min(len(chords), end_step // SLOT + 1)):
        root, tones = chord_at(slot * SLOT)
        for t in tones:
            pc_w[(root + t) % 12] += 2.0 if t in (0, 3, 4, 7) else 0.5
    preceding = [n for n in sorted(lead_notes) if max(0, start_step - 160) <= n[0] < start_step]
    if len(preceding) < 4:
        preceding = [n for n in sorted(lead_notes) if n[0] < start_step][-10:] or sorted(lead_notes)[:10]
    for _, p, d in preceding[-14:]:
        pc_w[p % 12] += 0.6 * min(4, d)

    major = np.array([0, 2, 4, 5, 7, 9, 11])
    scale = set(max(((major + r) % 12 for r in range(12)), key=lambda pcs: pc_w[pcs].sum()).tolist())

    def scale_tones(lo: int, hi: int) -> list[int]:
        return [p for p in range(lo, hi + 1) if p % 12 in scale]

    def snap(target: int, step: int, lo: int, hi: int, *, chord_only: bool = False, avoid: int | None = None) -> int:
        pool = core_chord_tones(step, lo, hi) if chord_only else (scale_tones(lo, hi) or core_chord_tones(step, lo, hi))
        return min(pool, key=lambda q: abs(q - target) + (12 if avoid is not None and q == avoid else 0))

    # Extract a recognizable 3-to-4-note source motif (preserving its actual rhythmic spacing & contour!)
    best_motif = []
    best_score = -1.0
    for i in range(max(0, len(preceding) - 3)):
        win = preceding[i : i + 4]
        span = win[-1][0] - win[0][0]
        if 4 <= span <= 14:
            uniq = len({n[1] % 12 for n in win})
            contour_var = sum(abs(win[k + 1][1] - win[k][1]) for k in range(len(win) - 1))
            sc = uniq * 2.0 + min(10.0, contour_var) + (0.02 * i)
            if sc > best_score:
                best_score = sc
                best_motif = win
    if not best_motif:
        best_motif = preceding[-3:] if len(preceding) >= 3 else [(0, 67, 2), (3, 69, 2), (6, 71, 4)]

    # Normalize motif onsets into Bar 1 (preserving original relative syncopation & pickup feel!)
    m0 = best_motif[0][0]
    lead_in_off = 2 if (m0 % 4 != 0) else 0  # Keep pickup feel if source motif starts off-beat!
    raw_offs = [lead_in_off]
    for k in range(1, len(best_motif)):
        gap = int(np.clip(best_motif[k][0] - best_motif[k - 1][0], 2, 4))
        nxt = raw_offs[-1] + gap
        if nxt <= 10:
            raw_offs.append(nxt)
    m_intervals = [best_motif[k][1] - best_motif[0][1] for k in range(len(raw_offs))]

    # --- Bar 1: CALL (faithful to source motif contour & rhythm, lands on chord tone, breathes >= 3 sixteenths!) ---
    events: list[tuple[int, int, int, int, str]] = []  # (step, pitch, dur, vel, expr)
    anchor1 = snap(69, start_step + raw_offs[0], 65, 73, chord_only=True)
    for i, (off, iv) in enumerate(zip(raw_offs, m_intervals)):
        st = start_step + off
        is_last = i == len(raw_offs) - 1
        prev_p = events[-1][1] if events else None
        p = snap(anchor1 + iv, st, 64, 76, chord_only=(i == 0 or is_last), avoid=prev_p)
        if is_last:
            dur = max(4, min(6, 13 - off))  # Ring cleanly, leave steps 13..15 (breath!)
            events.append((st, p, dur, 100, "vibrato"))
        else:
            dur = max(2, raw_offs[i + 1] - off)
            events.append((st, p, dur, 92 + 3 * i, "legato"))

    if solo_bars <= 2:
        # Short 2-bar guitar answer (when no 4-bar vocal break exists): Bar 1 Call -> Bar 2 Answer & Resolve
        bar2 = start_step + BAR
        r_root, _ = chord_at(bar2 + 4)
        res_p = min(core_chord_tones(bar2 + 4, 67, 77), key=lambda q: (0 if (q - r_root) % 12 in (0, 7) else 1, abs(q - (events[-1][1] + 2))))
        lead_p = snap(res_p - 2, bar2 + 2, 64, res_p - 1, avoid=events[-1][1])
        events.append((bar2 + 2, lead_p, 2, 96, "slide"))
        events.append((bar2 + 4, res_p, 8, 108, "bend_vibrato"))  # Steps 4..12, leaving Beat 4 open
    else:
        # --- Bar 2: RESPONSE (enters after breath, inverts or lifts the motif's tail, holds & breathes!) ---
        bar2 = start_step + BAR
        resp_offs = [min(10, o + 2) for o in raw_offs[:3]]
        # Keep the Call's rhythmic cell, transpose upward by a 3rd (+3 semitones) and resolve to Bar 2 chord tone
        prev_last = events[-1][1]
        for i, off in enumerate(resp_offs):
            st = bar2 + off
            is_last = i == len(resp_offs) - 1
            iv = m_intervals[i] if i < len(m_intervals) else 2
            target = (anchor1 + 3 + iv) if not is_last else max(prev_last + 2, anchor1 + 4)
            p = snap(target, st, 66, 78, chord_only=is_last, avoid=events[-1][1])
            if is_last:
                dur = max(4, min(6, 14 - off))  # Leaves breath before Bar 3!
                events.append((st, p, dur, 104, "vibrato"))
            else:
                dur = max(2, resp_offs[i + 1] - off)
                events.append((st, p, dur, 95 + 3 * i, "slide" if i == 0 else "legato"))

        # --- Bar 4 Climax target (choose singing chord tone on Bar 4, distinct from Bar 2's landing) ---
        bar3 = start_step + 2 * BAR
        bar4 = start_step + 3 * BAR
        b4_root, _ = chord_at(bar4)
        res_pool = core_chord_tones(bar4, 72, 80)
        resolved = min(
            res_pool,
            key=lambda q: (0 if (q - b4_root) % 12 in (0, 7, 4, 3) else 1, abs(q - 76) + (3 if q == events[-1][1] else 0)),
        )

        # --- Bar 3: LYRIC ARCH / BUILD (4 purposeful notes — breath on Beat 1 if motif is syncopated,
        #     building smoothly into Bar 4's climax bend without robotic 8th-note runs!) ---
        b3_offs = [2, 6, 9, 12] if lead_in_off > 0 else [0, 4, 8, 12]
        # Start from a resonant mid chord tone (not an abrupt octave drop!) and arc upward to resolved - 2
        start_b3 = snap(min(events[-1][1] - 2, resolved - 6), bar3 + b3_offs[0], 64, resolved - 4, chord_only=True)
        b3_pool = sorted(set(scale_tones(start_b3, resolved - 1)))
        if len(b3_pool) < 4:
            b3_pool = list(range(max(62, resolved - 7), resolved))
        picked_b3 = [b3_pool[min(len(b3_pool) - 1, round(i * (len(b3_pool) - 1) / 3))] for i in range(4)]
        for i in range(1, 4):
            if picked_b3[i] <= picked_b3[i - 1]:
                higher = [q for q in b3_pool if q > picked_b3[i - 1]]
                if higher:
                    picked_b3[i] = higher[0]
        for i, (off, p) in enumerate(zip(b3_offs, picked_b3)):
            nxt_off = b3_offs[i + 1] if i + 1 < len(b3_offs) else 16
            events.append((bar3 + off, p, nxt_off - off, 95 + 4 * i, "slide" if i == 2 else "legato"))

        # --- Bar 4: SINGING BEND-UP RESOLUTION (Beats 1-3 = 10 steps; Beat 4 open for Band Re-Entry!) ---
        events.append((bar4, resolved, 10, 114, "bend_vibrato"))

    # Convert to ArticulatedNote + purposeful pitchwheel curves ONLY on slide/vibrato/bend_vibrato notes
    solo_notes: list[ArticulatedNote] = []
    curves: list[tuple[int, int]] = []
    for st, pitch, dur, vel, expr in events:
        gate = 0.94 if expr in ("vibrato", "bend_vibrato") else 0.96
        solo_notes.append(ArticulatedNote("guitar_feature", st, pitch, dur, vel, "solo", gate, 0))
        t0 = st * TICKS_PER_STEP
        t1 = t0 + max(1, int(round(dur * TICKS_PER_STEP * gate)))
        span = t1 - t0
        if expr == "slide" and span > 40:
            glide = min(55, span // 3)
            curves.extend([(t0, -2800), (t0 + glide // 2, -900), (t0 + glide, 0), (t1 - 1, 0)])
        elif expr == "vibrato" and span >= TICKS_PER_BEAT:
            curves.append((t0, 0))
            vib_s = t0 + TICKS_PER_BEAT // 2
            step_tk = max(12, TICKS_PER_BEAT // 20)
            for tk in range(vib_s, t1 - step_tk, step_tk):
                ph = (tk - vib_s) / TICKS_PER_BEAT
                curves.append((tk, int(round(320 * min(1.0, ph * 2.2) * np.sin(2.0 * np.pi * 3.2 * ph)))))
            curves.append((t1 - 1, 0))
        elif expr == "bend_vibrato" and span >= TICKS_PER_BEAT:
            # 2-semitone (whole-step) or 1-semitone smooth bend up into singing climax + delayed vibrato
            bend_start = -4096
            rise = min(int(TICKS_PER_BEAT * 0.45), span // 3)
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                curves.append((t0 + int(round(frac * rise)), int(round(bend_start * ((1.0 - frac) ** 2)))))
            vib_s = t0 + rise + TICKS_PER_BEAT // 3
            step_tk = max(12, TICKS_PER_BEAT // 20)
            for tk in range(vib_s, t1 - step_tk, step_tk):
                ph = (tk - vib_s) / TICKS_PER_BEAT
                curves.append((tk, int(round(420 * min(1.0, ph * 2.0) * np.sin(2.0 * np.pi * 3.3 * ph)))))
            curves.append((t1 - 1, 0))
        else:
            curves.append((t0, 0))

    return solo_notes, {"guitar_feature": curves}
