"""Mode E: Cohesive section riff cells, guitar articulation (mute/open/sustain), and bass-drum-riff lock.

Keeps modes A/B/C/D untouched. Operates deterministically on the same BandPlanner proposals,
source harmony, source activity, and exact source lead/tempo without song-specific rules or random jitter.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from ..data.drums import CLASS_INDEX, class_to_gm
from ..tokens.vocab import N_POS
from .band_plan import STEPS
from .prototype import TICKS_PER_BEAT, TICKS_PER_STEP
from .source_aware import (
    ALL_CHANNELS,
    ALL_PROGRAMS,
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

OPEN_HAT = CLASS_INDEX["open_hat"]
RIDE = CLASS_INDEX["ride"]
MODE_E_CHANNELS = {**ALL_CHANNELS, "harmony_color": 7}
MODE_E_PROGRAMS = {**ALL_PROGRAMS, "harmony_color": 27}


@dataclass(frozen=True)
class ArticulatedNote:
    role: str
    step: int
    pitch: int
    dur: int
    vel: int
    kind: str = "normal"       # "mute", "open", "sustain", "solo", "normal"
    gate: float = 0.95         # fraction of dur*TICKS_PER_STEP held
    tick_offset: int = 0       # deterministic physical pick strum offset (>=0 ticks)

    @property
    def bar(self) -> int:
        return self.step // BAR

    @property
    def pos(self) -> int:
        return self.step % BAR


@dataclass(frozen=True)
class SectionBlock:
    start_bar: int   # 0-based inclusive
    end_bar: int     # 0-based exclusive
    tier: str        # "silent", "low", "mid", "high", "solo"
    mean_level: float


def segment_musical_sections(
    levels: np.ndarray,
    counts: np.ndarray | None,
    flat: bool,
    bars: int,
    *,
    full_song: bool = True,
    solo_window: tuple[int, int] | None = None,
) -> tuple[list[SectionBlock], list[str], list[int]]:
    """Group bars into stable >=4-bar musical sections (eliminating 1-2 bar tier ping-pong)."""
    counts_arr = np.asarray(counts, dtype=float) if counts is not None else np.ones(bars, dtype=float)
    lvl = np.asarray(levels, dtype=float)

    # 3-bar median + triangular smoothing across active spans so single-bar hiccups don't flip section feel
    smoothed = lvl.copy()
    for b in range(bars):
        if full_song and counts_arr[b] <= 0:
            smoothed[b] = 0.0
            continue
        nbrs = [lvl[k] for k in range(max(0, b - 1), min(bars, b + 2)) if not (full_song and counts_arr[k] <= 0)]
        med = float(np.median(nbrs)) if nbrs else float(lvl[b])
        smoothed[b] = 0.6 * med + 0.4 * float(lvl[b])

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
        elif smoothed[b] < 0.32 and (not full_song or counts_arr[b] < 0.72 * med_active):
            # Only drop to sparse half-note 'low' texture when source density truly thins out (<72% of active median),
            # preventing steady full-band rock verses with narrow dynamic range from collapsing to half-notes.
            raw_tiers.append("low")
        elif smoothed[b] > 0.60:
            raw_tiers.append("high")
        else:
            raw_tiers.append("mid")

    # Absorb short (<4 bar) active islands (except explicit solo or silent boundaries)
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
            replacement = None
            if left and right:
                if left[2] == right[2]:
                    replacement = left[2]
                else:
                    # Prefer merging into the longer adjacent block (or phrase-aligned block)
                    replacement = left[2] if (left[1] - left[0]) >= (right[1] - right[0]) else right[2]
            elif left:
                replacement = left[2]
            elif right:
                replacement = right[2]
            if replacement and replacement != t:
                for b in range(s, e):
                    tiers[b] = replacement
                changed = True
                break

    blocks: list[SectionBlock] = []
    i = 0
    while i < bars:
        j = i + 1
        while j < bars and tiers[j] == tiers[i]:
            j += 1
        blocks.append(SectionBlock(i, j, tiers[i], float(np.mean(smoothed[i:j])) if j > i else 0.0))
        i = j

    # Verified section entries for crashes / pre-entry drum fills (no back-to-back <4 bar spam)
    rank = {"silent": 0, "low": 1, "mid": 2, "solo": 2, "high": 3}
    entry_bars: list[int] = []
    last_entry = -8
    for idx, blk in enumerate(blocks):
        if blk.tier == "silent":
            continue
        prev_tier = blocks[idx - 1].tier if idx > 0 else "silent"
        is_lift = rank[blk.tier] > rank[prev_tier]
        is_solo_boundary = (blk.tier == "solo") or (prev_tier == "solo" and blk.tier in ("mid", "high"))
        if (is_lift or is_solo_boundary) and (blk.start_bar - last_entry >= 4):
            entry_bars.append(blk.start_bar)
            last_entry = blk.start_bar

    return blocks, tiers, entry_bars


def _chord_for_slot(chords: list, planner_guitar_by_slot: dict[int, list[Note]], slot: int) -> tuple[int, tuple[int, ...], int]:
    """Return (root_pc, tones, bass_pc) using confident source chord or planner fallback."""
    c = chords[slot] if slot < len(chords) else None
    if c is not None:
        return int(c.root), tuple(c.tones), int(c.bass)
    g_notes = planner_guitar_by_slot.get(slot, [])
    if g_notes:
        low = min(n.pitch for n in g_notes)
        root = low % 12
        pcs = sorted({(n.pitch - low) % 12 for n in g_notes})
        tones = tuple(pcs) if len(pcs) >= 2 else (0, 7)
        return root, tones, root
    # Fallback to nearest confident chord
    for dist in range(1, max(2, len(chords))):
        for k in (slot - dist, slot + dist):
            if 0 <= k < len(chords) and chords[k] is not None:
                return int(chords[k].root), tuple(chords[k].tones), int(chords[k].bass)
    return 0, (0, 7), 0


def _extract_2bar_riff_cell(
    block: SectionBlock,
    a_notes: list[Note],
    lead_notes: list[tuple[int, int, int]],
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Build a recognizable 2-bar rhythmic riff cell [(pos_in_bar, kind), ...] for (barA, barB) from planner + motif."""
    if block.tier == "low":
        # Spacious sustained chords: half-note holds in Bar A, Beat-4 gentle push in Bar B
        bar_a = [(0, "sustain"), (8, "sustain")]
        bar_b = [(0, "sustain"), (8, "open"), (12, "open")]
        return bar_a, bar_b

    # Vote across 8th-note positions in the section from planner guitar/bass/kick + lead motif
    vote = np.zeros(8, dtype=float)  # indices 0..7 correspond to steps 0,2,4,6,8,10,12,14
    n_bars = max(1, block.end_bar - block.start_bar)
    g_steps = {n.step for n in a_notes if n.role == "rhythm"}
    b_steps = {n.step for n in a_notes if n.role == "bass"}
    k_steps = {n.step for n in a_notes if n.role == "drums" and n.pitch == KICK}
    l_steps = {pos for pos, _, _ in lead_notes}

    for b in range(block.start_bar, block.end_bar):
        base = b * BAR
        for idx in range(8):
            st = base + 2 * idx
            vote[idx] += 0.55 * (st in g_steps) + 0.20 * (st in b_steps) + 0.10 * (st in k_steps) + 0.15 * (st in l_steps)
    vote /= n_bars

    if block.tier in ("mid", "solo"):
        # Recognizable mid-energy groove: Beat 1 open ring + chosen syncopated/half-bar open accent + 2-3 muted chugs
        mid_accent = 6 if (vote[3] > vote[4] + 0.12 and block.tier != "solo") else 8
        tail_accent = 12 if vote[6] >= vote[5] else 10
        bar_a_map = {0: "open", mid_accent: "open"}
        if mid_accent == 6:
            bar_a_map[8] = "sustain"
        else:
            bar_a_map[tail_accent] = "open"
        # Add 1-2 tight palm-muted 8th chugs where planner has strongest support (leaving Beat 1 open chord space to ring!)
        candidates = [2 * i for i in (2, 3, 5, 6, 7) if (2 * i) not in bar_a_map]
        candidates.sort(key=lambda pos: -vote[pos // 2])
        max_mutes = 1 if block.tier == "solo" else 2
        for pos in candidates[:max_mutes]:
            bar_a_map[pos] = "mute"
        bar_a = sorted(bar_a_map.items())

        # Bar B preserves Bar A's first half (steps 0..7) and answers with a cleaner second-half sustain/push
        bar_b_map = {p: k for p, k in bar_a_map.items() if p < 8}
        bar_b_map[8] = "sustain"
        bar_b_map[14 if vote[7] > vote[6] + 0.1 else 12] = "open"
        return bar_a, sorted(bar_b_map.items())

    # "high" tier (Chorus / heavy drive):
    # Punchy metal riff hook: Beat 1 open ring (skips step 2 so Beat 1 actually rings as a quarter!),
    # syncopated push or muted chug pair on 4,6, strong open anchor on 8, driving second-half chug/accent.
    sync_first = 6 if vote[3] >= 0.35 else 4
    bar_a_map: dict[int, str] = {
        0: "open",
        4: "mute",
        6: "open" if sync_first == 6 and vote[3] > vote[2] + 0.08 else "mute",
        8: "open",
    }
    # Second half of Bar A: pick motif-supported accent (12 or 10) + tight muted chugs
    if vote[5] > vote[6] + 0.12:
        bar_a_map[10] = "open"
        bar_a_map[12] = "mute"
        bar_a_map[14] = "mute"
    else:
        bar_a_map[10] = "mute"
        bar_a_map[12] = "open"
        if vote[7] >= 0.25:
            bar_a_map[14] = "mute"
    bar_a = sorted(bar_a_map.items())

    # Bar B keeps Bar A's exact opening hook (0..8) and gives an answering second-half hold + pickup push
    bar_b_map = {p: k for p, k in bar_a_map.items() if p <= 8}
    bar_b_map[8] = "sustain"
    bar_b_map[12] = "open"
    bar_b_map[14] = "mute"
    return bar_a, sorted(bar_b_map.items())


def _compute_role_guided_energy(
    counts: np.ndarray,
    levels: np.ndarray,
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    bars: int,
    *,
    window_parts: dict | None,
    lead_key,
    full_song: bool,
) -> tuple[np.ndarray, dict]:
    """Role-aware section energy for full narrow-band songs; falls back to Mode E `levels` whenever uncertain.

    - On short windows (`not full_song` or `bars < 16`) or dynamic-contrast songs (`cv >= 0.22`),
      returns Mode E's exact `levels` untouched so section tiers never drift away from source counts.
    - On full-song narrow-band tracks (`cv < 0.22`), lifts/drops require BOTH independent role activity
      (harmony/bass/drums spread >= 0.30) AND 4-bar harmony/lead motif return agreement, using zero-lag
      centered 3-bar smoothing.
    """
    counts_arr = np.asarray(counts, dtype=float)
    base_lvl = np.asarray(levels, dtype=float)
    active = counts_arr > 0 if full_song else np.ones(bars, dtype=bool)
    if (not full_song) or bars < 16 or int(active.sum()) < 16 or window_parts is None:
        return base_lvl.copy(), {"used_role_guided_tiers": False, "reason": "kept_mode_e_tiers_short_or_no_parts"}

    act_c = counts_arr[active]
    cv = float(np.std(act_c) / max(1e-6, np.mean(act_c)))
    if cv >= 0.22:
        return base_lvl.copy(), {"used_role_guided_tiers": False, "reason": "clear_dynamic_range_kept_mode_e_tiers", "counts_cv": round(cv, 3)}

    # Separate per-bar source activity by role (drums, bass, harmony)
    role_sets = {r: [set() for _ in range(bars)] for r in ("drums", "bass", "harmony")}
    for key, ns in window_parts.items():
        if key == lead_key:
            continue
        r = "drums" if key[1] == 9 else "bass" if 32 <= key[2] <= 39 else "harmony"
        for pos, _, _ in ns:
            b = pos // BAR
            if 0 <= b < bars:
                role_sets[r][b].add(pos)
    r_arr = {r: np.array([len(s) for s in sets], dtype=float) for r, sets in role_sets.items()}

    def norm_act(arr: np.ndarray) -> tuple[np.ndarray, float]:
        vals = arr[active]
        lo, hi = np.quantile(vals, (0.15, 0.85))
        if hi - lo < 1e-6:
            return np.where(active, 0.5, 0.0), 0.0
        normed = np.where(active, np.clip((arr - lo) / (hi - lo), 0.0, 1.0), 0.0)
        return normed, float((hi - lo) / max(1e-6, hi))

    h_lvl, h_sp = norm_act(r_arr["harmony"])
    b_lvl, b_sp = norm_act(r_arr["bass"])
    d_lvl, d_sp = norm_act(r_arr["drums"])
    role_energy = 0.45 * h_lvl + 0.35 * b_lvl + 0.20 * d_lvl
    role_spread = float(np.quantile(role_energy[active], 0.85) - np.quantile(role_energy[active], 0.15))

    # 4-bar motif return (both harmony root loop AND lead presence/return)
    bar_sigs = []
    for b in range(bars):
        c0 = chords[2 * b] if 2 * b < len(chords) else None
        c1 = chords[2 * b + 1] if 2 * b + 1 < len(chords) else None
        bar_sigs.append((c0.root if c0 is not None else -1, c1.root if c1 is not None else -1))
    lead_on = np.zeros(bars, dtype=float)
    for pos, _, _ in lead_notes:
        b = pos // BAR
        if 0 <= b < bars:
            lead_on[b] += 1.0
    motif_return = np.zeros(bars, dtype=float)
    for b in range(0, max(0, bars - 3)):
        win = tuple(bar_sigs[b : b + 4])
        if all(x == (-1, -1) for x in win):
            continue
        matches = sum(1 for k in range(0, bars - 3) if abs(k - b) >= 4 and tuple(bar_sigs[k : k + 4]) == win)
        if matches > 0:
            has_lead = float(np.mean(lead_on[b : b + 4] > 0))
            for j in range(b, min(bars, b + 4)):
                motif_return[j] = max(motif_return[j], min(1.0, (0.65 + 0.35 * has_lead) * min(1.0, matches / 2.0)))

    has_motif_support = int(np.sum(motif_return > 0.3)) >= 8
    if role_spread < 0.30 or not has_motif_support:
        return base_lvl.copy(), {
            "used_role_guided_tiers": False,
            "reason": "insufficient_role_or_motif_support_fallback_mode_e",
            "counts_cv": round(cv, 3),
            "role_spread": round(role_spread, 3),
            "motif_return_bars": int(np.sum(motif_return > 0.3)),
        }

    # Combine role activity & motif return with zero-lag centered 3-bar smoothing
    joint = 0.45 * base_lvl + 0.35 * role_energy + 0.20 * (role_energy * (0.5 + 0.5 * motif_return))
    centered = np.zeros(bars, dtype=float)
    for b in range(bars):
        if not active[b]:
            continue
        nbrs = [joint[k] for k in range(max(0, b - 1), min(bars, b + 2)) if active[k]]
        centered[b] = float(np.mean(nbrs)) if nbrs else float(joint[b])
    q15, q85 = np.quantile(centered[active], (0.15, 0.85))
    if q85 - q15 < 0.16:
        return base_lvl.copy(), {"used_role_guided_tiers": False, "reason": "flat_joint_energy_fallback_mode_e"}
    out = np.where(active, np.clip((centered - q15) / (q85 - q15), 0.0, 1.0), 0.0)
    return out, {
        "used_role_guided_tiers": True,
        "counts_cv": round(cv, 3),
        "role_spread": round(role_spread, 3),
        "harmony_spread": round(h_sp, 3),
        "bass_spread": round(b_sp, 3),
        "drums_spread": round(d_sp, 3),
        "motif_return_bars": int(np.sum(motif_return > 0.3)),
    }


def build_cohesive_mode_e(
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
    prepare_post_solo: bool = False,
    guitar_articulation: str = "legacy",
    riff_phrase_mode: str = "legacy",
    section_energy_mode: str = "legacy",
    harmony_color_mode: str = "legacy",
    planner_harmony: list[int] | None = None,
    window_parts: dict | None = None,
    lead_key=None,
    riff_cell_ranker_probs8: np.ndarray | None = None,
    riff_cell_ranker_scope: str = "off",
    riff_cell_ranker_alpha: float = 0.0,
    riff_cell_ranker_margin: float = 0.0,
) -> tuple[list[ArticulatedNote], dict]:
    """Construct Mode E arrangement with cohesive section riff cells and locked bass/drums."""
    if guitar_articulation not in ("legacy", "articulated_v1", "tab_pick_v1"):
        raise ValueError(f"Unsupported guitar_articulation: {guitar_articulation}")
    if riff_phrase_mode not in ("legacy", "phrase_answer_v1", "phrase_answer_v2", "phrase_answer_v3"):
        raise ValueError(f"Unsupported riff_phrase_mode: {riff_phrase_mode}")
    if section_energy_mode not in ("legacy", "role_guided_v1", "role_guided_v2", "role_guided_v3"):
        raise ValueError(f"Unsupported section_energy_mode: {section_energy_mode}")
    if harmony_color_mode not in ("legacy", "color_layer_v1"):
        raise ValueError(f"Unsupported harmony_color_mode: {harmony_color_mode}")
    if riff_cell_ranker_scope not in ("off", "section_cells", "transitions_only", "small_edit_rule", "small_edit_joint8"):
        raise ValueError(f"Unsupported riff_cell_ranker_scope: {riff_cell_ranker_scope}")
    use_art_v1 = guitar_articulation in ("articulated_v1", "tab_pick_v1")
    rest_set = set(rests)
    counts_arr = np.asarray(counts, dtype=float) if counts is not None else np.ones(bars, dtype=float)
    use_rg = section_energy_mode in ("role_guided_v1", "role_guided_v2", "role_guided_v3")
    role_energy_info = {"used_role_guided_tiers": False, "mode": section_energy_mode}
    tier_levels = levels
    if use_rg:
        tier_levels, role_energy_info = _compute_role_guided_energy(
            counts_arr, levels, lead_notes, chords, bars,
            window_parts=window_parts, lead_key=lead_key, full_song=full_song,
        )
        role_energy_info["mode"] = section_energy_mode
    blocks, tiers, entry_bars = segment_musical_sections(
        tier_levels, counts_arr, flat, bars, full_song=full_song, solo_window=solo_window
    )
    entry_set = set(entry_bars)
    pre_entry_bars = {e - 1: e for e in entry_bars if e - 1 >= 0 and tiers[e - 1] != "silent"}

    planner_g_by_slot: dict[int, list[Note]] = defaultdict(list)
    for n in _role(a_notes, "rhythm"):
        planner_g_by_slot[n.step // SLOT].append(n)

    lead_onsets_per_bar = np.zeros(bars, dtype=int)
    for pos, _, _ in lead_notes:
        b_i = pos // BAR
        if 0 <= b_i < bars:
            lead_onsets_per_bar[b_i] += 1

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
    section_cells_summary = []
    ranker_records: list[dict] = []
    ranker_active = (
        (riff_cell_ranker_scope == "small_edit_rule")
        or (riff_cell_ranker_scope != "off" and riff_cell_ranker_probs8 is not None)
    )
    if ranker_active:
        from . import joint_cell_ranker as jcr
        if riff_cell_ranker_scope in ("small_edit_rule", "small_edit_joint8"):
            from . import joint_riff_refiner as jrr
    lead_occ_steps: set[int] = set()
    if riff_cell_ranker_scope in ("small_edit_rule", "small_edit_joint8"):
        for p_l, _, d_l in lead_notes:
            if d_l > 0:
                for st_l in range(int(p_l), int(p_l + d_l)):
                    lead_occ_steps.add(st_l)

    def _lead_competes_at(abs_step: int) -> bool:
        return any(p < abs_step + 2 and (p + d) > abs_step for p, _, d in lead_notes if d > 0)

    def _build_bar_cell_map(
        base_ca: list[tuple[int, str]],
        base_cb: list[tuple[int, str]],
        *,
        b: int,
        rel: int,
        blk: SectionBlock,
        is_final_bar: bool,
        is_pre_entry: bool,
        is_phrase_end: bool,
        mid_bar_chord_change: bool,
        bar_drop: bool,
        lead_busy_bar: bool,
        bar_rise_guitar: bool,
        r1: int,
        record_report: bool,
    ) -> dict[int, str]:
        bar_lo = b * BAR
        base_cell = list(base_ca if rel % 2 == 0 else base_cb)
        cell_map = dict(base_cell)
        if is_final_bar:
            return {0: "sustain"}
        if mid_bar_chord_change and cell_map.get(8) not in ("open", "sustain"):
            cell_map[8] = "open"
        if bar_drop:
            for p in [k for k in list(cell_map) if k not in (0, 8) and cell_map[k] == "mute"]:
                del cell_map[p]
            if blk.tier == "high" and 14 in cell_map and cell_map[14] == "mute":
                del cell_map[14]
            if record_report:
                report["role_guided_drop_bars"] = int(report["role_guided_drop_bars"]) + 1
        elif lead_busy_bar:
            if section_energy_mode == "role_guided_v3":
                cands_p = (14,) if blk.tier == "high" else (10, 14)
                trimmed = 0
                for p in cands_p:
                    if p in cell_map and cell_map[p] == "mute" and _lead_competes_at(bar_lo + p):
                        del cell_map[p]
                        trimmed += 1
                if record_report and trimmed > 0:
                    report["role_guided_lead_space_bars"] = int(report["role_guided_lead_space_bars"]) + 1
            elif section_energy_mode == "role_guided_v2" and blk.tier == "high":
                if 14 in cell_map and cell_map[14] == "mute":
                    del cell_map[14]
                if record_report:
                    report["role_guided_lead_space_bars"] = int(report["role_guided_lead_space_bars"]) + 1
            else:
                for p in [k for k in list(cell_map) if k in (10, 14) and cell_map[k] == "mute"]:
                    del cell_map[p]
                if record_report:
                    report["role_guided_lead_space_bars"] = int(report["role_guided_lead_space_bars"]) + 1
        elif bar_rise_guitar:
            if blk.tier == "low" and 12 not in cell_map:
                cell_map[12] = "open"
            elif blk.tier == "mid" and 14 not in cell_map:
                cell_map[14] = "mute"
            if record_report:
                report["role_guided_rise_bars"] = int(report["role_guided_rise_bars"]) + 1
        if is_pre_entry and blk.tier != "solo":
            for p in [k for k in cell_map if k >= 12]:
                del cell_map[p]
            cell_map[12] = "open"
            cell_map[14] = "open"
            if record_report:
                report["transition_pushes"] = int(report["transition_pushes"]) + 1
        elif is_pre_entry and blk.tier == "solo":
            for p in [k for k in cell_map if k >= 8]:
                del cell_map[p]
            cell_map[8] = "sustain"
            cell_map[12] = "mute"
            cell_map[14] = "open"
            if record_report:
                report["solo_exit_pickups"] = int(report["solo_exit_pickups"]) + 1
        elif is_phrase_end and riff_phrase_mode == "phrase_answer_v3" and blk.tier in ("low", "mid", "high"):
            lead_h2 = sum(
                max(0, min(bar_lo + BAR, p + d) - max(bar_lo + 8, p))
                for p, _, d in lead_notes
                if p < bar_lo + BAR and p + d > bar_lo + 8
            )
            is_sec_end = (b == blk.end_bar - 1)
            nxt_changes = (
                b + 1 < bars and tiers[b + 1] != "silent"
                and _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))[0] != r1
            )
            if lead_h2 == 0:
                for p in [k for k in cell_map if k >= 8]:
                    del cell_map[p]
                cell_map[8] = "open"
                cell_map[12] = "open"
                if is_sec_end or nxt_changes:
                    cell_map[14] = "mute"
                if record_report:
                    report["phrase_answer_fills"] = int(report["phrase_answer_fills"]) + 1
                    report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                    report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
            elif (is_sec_end and lead_h2 >= 4) or lead_h2 >= 6:
                for p in [k for k in cell_map if k >= 8]:
                    del cell_map[p]
                cell_map[8] = "open"
                cell_map[12] = "mute"
                if record_report:
                    report["phrase_answer_stops"] = int(report["phrase_answer_stops"]) + 1
                    report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                    report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
            else:
                if record_report:
                    report["phrase_answer_skipped_core_kept"] = int(report.get("phrase_answer_skipped_core_kept", 0)) + 1
        elif is_phrase_end and riff_phrase_mode == "phrase_answer_v2" and blk.tier in ("low", "mid", "high"):
            lead_h2 = sum(
                max(0, min(bar_lo + BAR, p + d) - max(bar_lo + 8, p))
                for p, _, d in lead_notes
                if p < bar_lo + BAR and p + d > bar_lo + 8
            )
            is_sec_end = (b == blk.end_bar - 1)
            if is_sec_end:
                for p in [k for k in cell_map if k >= 8]:
                    del cell_map[p]
                if lead_h2 >= 4:
                    cell_map[8] = "open"
                    cell_map[12] = "mute"
                    if record_report:
                        report["phrase_answer_stops"] = int(report["phrase_answer_stops"]) + 1
                else:
                    cell_map[8] = "open"
                    cell_map[12] = "open"
                    cell_map[14] = "mute"
                    if record_report:
                        report["phrase_answer_fills"] = int(report["phrase_answer_fills"]) + 1
                if record_report:
                    report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                    report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
            elif lead_h2 == 0:
                for p in [k for k in cell_map if k >= 8]:
                    del cell_map[p]
                cell_map[8] = "open"
                cell_map[12] = "open"
                cell_map[14] = "mute"
                if record_report:
                    report["phrase_answer_fills"] = int(report["phrase_answer_fills"]) + 1
                    report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                    report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
            elif lead_h2 >= 6:
                for p in [k for k in cell_map if k >= 8]:
                    del cell_map[p]
                cell_map[8] = "open"
                cell_map[12] = "mute"
                if record_report:
                    report["phrase_answer_stops"] = int(report["phrase_answer_stops"]) + 1
                    report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                    report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
            else:
                if record_report:
                    report["phrase_answer_skipped_core_kept"] = int(report.get("phrase_answer_skipped_core_kept", 0)) + 1
        elif is_phrase_end and riff_phrase_mode == "phrase_answer_v1" and blk.tier in ("low", "mid", "high"):
            lead_h2 = sum(
                max(0, min(bar_lo + BAR, p + d) - max(bar_lo + 8, p))
                for p, _, d in lead_notes
                if p < bar_lo + BAR and p + d > bar_lo + 8
            )
            for p in [k for k in cell_map if k >= 8]:
                del cell_map[p]
            if lead_h2 >= 4:
                cell_map[8] = "open"
                cell_map[12] = "mute"
                if record_report:
                    report["phrase_answer_stops"] = int(report["phrase_answer_stops"]) + 1
            else:
                cell_map[8] = "open"
                cell_map[10] = "mute"
                cell_map[12] = "open"
                cell_map[14] = "open"
                if record_report:
                    report["phrase_answer_fills"] = int(report["phrase_answer_fills"]) + 1
            if record_report:
                report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
        elif is_phrase_end and blk.tier in ("mid", "high"):
            for p in [k for k in cell_map if k >= 8]:
                del cell_map[p]
            cell_map[8] = "sustain"
            cell_map[12] = "open"
            if b + 1 < bars and tiers[b + 1] != "silent":
                nxt_r, _, _ = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
                if nxt_r != r1:
                    cell_map[14] = "mute"
            if record_report:
                report.setdefault("phrase_answer_bars_1based", []).append(b + 1)
                report["phrase4_turnarounds"] = int(report["phrase4_turnarounds"]) + 1
        return cell_map

    for blk in blocks:
        if blk.tier == "silent":
            continue
        default_cell_a, default_cell_b = _extract_2bar_riff_cell(blk, a_notes, lead_notes)
        cell_a, cell_b = default_cell_a, default_cell_b

        blk_active = [counts_arr[k] for k in range(blk.start_bar, blk.end_bar) if counts_arr[k] > 0]
        blk_med = float(np.median(blk_active)) if blk_active else med_active

        # Precompute bar contexts for this section block so section_cells ranking simulates exact bar rules
        bar_ctxs: list[dict] = []
        for b in range(blk.start_bar, blk.end_bar):
            rel = b - blk.start_bar
            is_phrase_end = (rel % 4 == 3) or (b == blk.end_bar - 1)
            is_pre_entry = b in pre_entry_bars
            if use_rg and not full_song:
                is_final_bar = (b == last_active_bar) and (counts_arr[b] < 0.50 * med_active)
            else:
                is_final_bar = (b == last_active_bar) and (sparse_final_cadence or b == bars - 1)
            lvl = float(levels[b])
            lead_on = bool(lead_bars[b])
            rel_act = float(counts_arr[b] / max(1.0, blk_med)) if (use_rg and counts_arr[b] > 0) else 1.0
            bar_drop = use_rg and (blk.tier != "solo") and (not is_final_bar) and (rel_act <= 0.78)
            bar_rise = use_rg and (blk.tier != "solo") and (not is_final_bar) and (rel_act >= 1.22)
            lead_dense_bar = int(lead_onsets_per_bar[b]) >= 5
            if section_energy_mode in ("role_guided_v2", "role_guided_v3"):
                lead_busy_bar = (
                    ((blk.tier in ("low", "mid")) and lead_dense_bar)
                    or (blk.tier == "high" and int(lead_onsets_per_bar[b]) >= (5 if section_energy_mode == "role_guided_v3" else 6))
                ) and (not is_pre_entry)
                bar_rise_guitar = bar_rise and (not lead_dense_bar)
            else:
                lead_busy_bar = (section_energy_mode == "role_guided_v1") and (blk.tier in ("low", "mid")) and lead_dense_bar and (not bar_rise) and (not is_pre_entry)
                bar_rise_guitar = bar_rise
            slot0, slot1 = 2 * b, 2 * b + 1
            r0, tones0, b_pc0 = _chord_for_slot(chords, planner_g_by_slot, slot0)
            r1, tones1, b_pc1 = _chord_for_slot(chords, planner_g_by_slot, slot1)
            mid_bar_chord_change = (r0, tones0) != (r1, tones1) and (slot1 not in rest_set)
            nxt_changes_bass = False
            if (is_phrase_end or is_pre_entry) and not is_final_bar and (b + 1 < bars) and tiers[b + 1] != "silent":
                _, _, nxt_b_pc = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
                nxt_changes_bass = (nxt_b_pc != b_pc1) and ((28 + (nxt_b_pc - 28) % 12) != (28 + (b_pc1 - 28) % 12))
            bar_ctxs.append({
                "b": b, "rel": rel, "is_phrase_end": is_phrase_end, "is_pre_entry": is_pre_entry,
                "pre_entry_target_tier": tiers[pre_entry_bars[b]] if is_pre_entry else None,
                "is_final_bar": is_final_bar, "lvl": lvl, "lead_on": lead_on,
                "bar_drop": bar_drop, "bar_rise": bar_rise, "lead_busy_bar": lead_busy_bar,
                "bar_rise_guitar": bar_rise_guitar, "r0": r0, "tones0": tones0, "b_pc0": b_pc0,
                "r1": r1, "tones1": tones1, "b_pc1": b_pc1, "mid_bar_chord_change": mid_bar_chord_change,
                "next_bar_changes_bass": nxt_changes_bass,
            })

        if ranker_active and riff_cell_ranker_scope == "section_cells":
            pool = jcr.generate_section_cell_pool(blk.tier, default_cell_a, default_cell_b)
            scored_pool = []
            bar_idx_list = [c["b"] for c in bar_ctxs]
            for cand in pool:
                st_list = []
                for ctx in bar_ctxs:
                    cm = _build_bar_cell_map(
                        cand["cell_a"], cand["cell_b"],
                        b=ctx["b"], rel=ctx["rel"], blk=blk,
                        is_final_bar=ctx["is_final_bar"], is_pre_entry=ctx["is_pre_entry"],
                        is_phrase_end=ctx["is_phrase_end"], mid_bar_chord_change=ctx["mid_bar_chord_change"],
                        bar_drop=ctx["bar_drop"], lead_busy_bar=ctx["lead_busy_bar"],
                        bar_rise_guitar=ctx["bar_rise_guitar"], r1=ctx["r1"], record_report=False,
                    )
                    st_arr, _ = jcr.simulate_bar_bgk_states(
                        cm, bar_idx=ctx["b"], tier=blk.tier,
                        is_final_bar=ctx["is_final_bar"], is_pre_entry=ctx["is_pre_entry"],
                        pre_entry_target_tier=ctx["pre_entry_target_tier"],
                        mid_bar_chord_change=ctx["mid_bar_chord_change"],
                        bar_drop=ctx["bar_drop"], bar_rise=ctx["bar_rise"],
                        rest_set=rest_set, next_bar_changes_bass=ctx["next_bar_changes_bass"],
                        is_phrase_end=ctx["is_phrase_end"],
                    )
                    st_list.append(st_arr)
                metrics = jcr.score_bar_sequence(
                    bar_idx_list, st_list, riff_cell_ranker_probs8, alpha_prior=riff_cell_ranker_alpha,
                )
                scored_pool.append({**cand, "states_by_bar": st_list, "metrics": metrics})
            chosen_cand, blk_rank_info = jcr.select_best_candidate(scored_pool, margin_tau=riff_cell_ranker_margin)
            cell_a, cell_b = chosen_cand["cell_a"], chosen_cand["cell_b"]
            blk_rank_info["bars_one_based"] = [blk.start_bar + 1, blk.end_bar]
            blk_rank_info["tier"] = blk.tier
            ranker_records.append(blk_rank_info)

        section_cells_summary.append({
            "bars_one_based": [blk.start_bar + 1, blk.end_bar],
            "tier": blk.tier,
            "bar_a_cell": cell_a,
            "bar_b_cell": cell_b,
        })

        for ctx in bar_ctxs:
            b = ctx["b"]
            bar_lo = b * BAR
            rel = ctx["rel"]
            is_phrase_end = ctx["is_phrase_end"]
            is_pre_entry = ctx["is_pre_entry"]
            is_final_bar = ctx["is_final_bar"]
            lvl = ctx["lvl"]
            lead_on = ctx["lead_on"]
            bar_drop = ctx["bar_drop"]
            bar_rise = ctx["bar_rise"]
            lead_busy_bar = ctx["lead_busy_bar"]
            bar_rise_guitar = ctx["bar_rise_guitar"]
            r0, tones0, b_pc0 = ctx["r0"], ctx["tones0"], ctx["b_pc0"]
            r1, tones1, b_pc1 = ctx["r1"], ctx["tones1"], ctx["b_pc1"]
            mid_bar_chord_change = ctx["mid_bar_chord_change"]

            cell_map = _build_bar_cell_map(
                cell_a, cell_b,
                b=b, rel=rel, blk=blk,
                is_final_bar=is_final_bar, is_pre_entry=is_pre_entry,
                is_phrase_end=is_phrase_end, mid_bar_chord_change=mid_bar_chord_change,
                bar_drop=bar_drop, lead_busy_bar=lead_busy_bar,
                bar_rise_guitar=bar_rise_guitar, r1=r1, record_report=True,
            )

            if (
                ranker_active
                and riff_cell_ranker_scope == "transitions_only"
                and (not is_final_bar)
                and ((is_pre_entry and blk.tier != "solo") or (is_phrase_end and blk.tier in ("mid", "high")))
            ):
                t_pool = jcr.generate_transition_turnaround_pool(cell_map, is_pre_entry=is_pre_entry, tier=blk.tier)
                scored_t = []
                for cand in t_pool:
                    st_arr, _ = jcr.simulate_bar_bgk_states(
                        cand["cell_map"], bar_idx=b, tier=blk.tier,
                        is_final_bar=False, is_pre_entry=is_pre_entry,
                        pre_entry_target_tier=ctx["pre_entry_target_tier"],
                        mid_bar_chord_change=mid_bar_chord_change,
                        bar_drop=bar_drop, bar_rise=bar_rise,
                        rest_set=rest_set, next_bar_changes_bass=ctx["next_bar_changes_bass"],
                        is_phrase_end=is_phrase_end,
                    )
                    metrics = jcr.score_bar_sequence(
                        [b], [st_arr], riff_cell_ranker_probs8,
                        alpha_prior=riff_cell_ranker_alpha, step_slice=slice(8, 16),
                    )
                    scored_t.append({**cand, "states_by_bar": [st_arr], "metrics": metrics})
                chosen_t, t_rank_info = jcr.select_best_candidate(scored_t, margin_tau=riff_cell_ranker_margin)
                cell_map = dict(chosen_t["cell_map"])
                t_rank_info["bar_one_based"] = b + 1
                t_rank_info["tier"] = blk.tier
                t_rank_info["kind"] = "pre_entry" if is_pre_entry else "phrase_end"
                ranker_records.append(t_rank_info)
            elif (
                ranker_active
                and riff_cell_ranker_scope in ("small_edit_rule", "small_edit_joint8")
                and (not is_final_bar)
                and (blk.tier != "solo")
                and (is_pre_entry or is_phrase_end)
            ):
                lead_h2 = sum(
                    max(0, min(bar_lo + BAR, p + d) - max(bar_lo + 8, p))
                    for p, _, d in lead_notes
                    if p < bar_lo + BAR and p + d > bar_lo + 8
                )
                nxt_changes_chord = False
                if b + 1 < bars and tiers[b + 1] != "silent":
                    nxt_r_c, _, _ = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
                    nxt_changes_chord = nxt_r_c != r1
                se_pool = jrr.generate_small_edit_pool(
                    cell_map,
                    bar_idx=b,
                    tier=blk.tier,
                    is_pre_entry=is_pre_entry,
                    pre_entry_target_tier=ctx["pre_entry_target_tier"],
                    is_phrase_end=is_phrase_end,
                    mid_bar_chord_change=mid_bar_chord_change,
                    bar_drop=bar_drop,
                    bar_rise=bar_rise,
                    rest_set=rest_set,
                    next_bar_changes_bass=ctx["next_bar_changes_bass"],
                    lead_h2_steps=lead_h2,
                    lead_occ_steps=lead_occ_steps,
                )
                if riff_cell_ranker_scope == "small_edit_rule":
                    chosen_se, se_info = jrr.select_simple_rule_edit(
                        se_pool,
                        bar_lo=bar_lo,
                        lead_h2_steps=lead_h2,
                        lead_occ_steps=lead_occ_steps,
                        is_pre_entry=is_pre_entry,
                        next_bar_changes_chord=nxt_changes_chord,
                        tier=blk.tier,
                    )
                else:
                    chosen_se, se_info = jrr.select_joint8_refiner_edit(
                        se_pool,
                        riff_cell_ranker_probs8,
                        bar_idx=b,
                        alpha_prior=riff_cell_ranker_alpha,
                        margin_tau=riff_cell_ranker_margin,
                    )
                cell_map = dict(chosen_se["cell_map"])
                se_info["bar_one_based"] = b + 1
                se_info["tier"] = blk.tier
                se_info["kind"] = "pre_entry" if is_pre_entry else "phrase_end"
                se_info["lead_h2_steps"] = int(lead_h2)
                ranker_records.append(se_info)

            # Filter out any step falling inside a genuine silent half-bar rest
            bar_attacks = sorted(
                (pos, kind)
                for pos, kind in cell_map.items()
                if ((bar_lo + pos) // SLOT) not in rest_set
            )
            if not bar_attacks:
                continue

            # --- 1. RHYTHM GUITAR ---
            base_vel = int(round(68 + 30 * lvl)) - (5 if lead_on and blk.tier != "high" else 0) - (8 if blk.tier == "solo" else 0)
            open_accent_positions: list[int] = []

            for idx_a, (pos, kind) in enumerate(bar_attacks):
                step = bar_lo + pos
                nxt_pos = bar_attacks[idx_a + 1][0] if idx_a + 1 < len(bar_attacks) else BAR
                # Truncate across a mid-bar chord change so old chord never bleeds over the new chord at pos=8
                if pos < 8 < nxt_pos and mid_bar_chord_change:
                    nxt_pos = 8
                span = max(1, nxt_pos - pos)
                root_pc, tones, _ = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                g_root = 40 + (root_pc - 40) % 12

                beat_bonus = 9 if pos == 0 else 6 if pos == 8 else 4 if pos in (6, 12) else 0
                if kind == "mute":
                    dur = min(2, span)
                    if use_art_v1:
                        # Crisp damped palm-mute chug (clearly separated from open/sustain, zero randomness)
                        gate = 0.44 if dur == 2 else 0.58
                        vel = int(np.clip(base_vel - 13 + (4 if pos % 4 == 0 else 0), 44, 88))
                        strum = 2
                    else:
                        gate = 0.62 if dur == 2 else 0.78
                        vel = int(np.clip(base_vel - 8 + (3 if pos % 4 == 0 else 0), 48, 96))
                        strum = 2
                    # Tight palm-muted low root + softer fifth dyad
                    out_notes.append(ArticulatedNote("rhythm", step, g_root, dur, vel, "mute", gate, 0))
                    if 7 in tones:
                        out_notes.append(ArticulatedNote("rhythm", step, g_root + 7, dur, max(40, vel - 12), "mute", gate, strum))
                    report["guitar_mute_hits"] = int(report["guitar_mute_hits"]) + 1
                else:
                    open_accent_positions.append(pos)
                    if use_art_v1:
                        # Bound strictly by next attack and half-bar chord boundary (already reflected in span);
                        # let open power chords ring naturally across their slot with a clean pick-reset breath!
                        if is_final_bar:
                            dur = 12
                            gate = 0.98
                            strum = 5
                        elif kind == "sustain":
                            dur = span
                            gate = 0.97
                            strum = 6 if (blk.tier == "low" or dur >= 6) else 5
                        else:  # "open"
                            dur = span
                            if is_phrase_end and pos >= 12:
                                # Deliberate phrase-ending release breath before next 4-bar downbeat
                                gate = 0.82
                            elif dur <= 4:
                                gate = 0.88
                            else:
                                gate = 0.91
                            strum = 4
                        phrase_end_bonus = (4 if (is_phrase_end and pos == 12) else -4 if (is_phrase_end and pos == 14) else 0)
                        vel = int(np.clip(base_vel + beat_bonus + (7 if kind == "sustain" else 4) + phrase_end_bonus, 58, 118))
                        vel_step = 2
                    else:
                        dur = (12 if is_final_bar else span) if kind == "sustain" else min(span, 6 if blk.tier == "low" else 4)
                        gate = 0.96
                        vel = int(np.clip(base_vel + beat_bonus + (6 if kind == "sustain" else 4), 58, 116))
                        strum = 5
                        vel_step = 3
                    if style == "metal":
                        voicing = (0, 7, 12) if 7 in tones else (*tones[:2], 12)
                        # In spacious low/sustain bars, let subtle major/minor 10th ring cleanly on top of open holds
                        col = _color_tone(chords[step // SLOT]) if (step // SLOT) < len(chords) and chords[step // SLOT] is not None else None
                        if blk.tier == "low" and kind == "sustain" and col is not None and dur >= 6:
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
                                max(48, vel - vel_step * s_idx),
                                kind,
                                gate,
                                strum * s_idx,  # deterministic downward pick travel across strings
                            )
                        )
                    report[f"guitar_{kind}_hits"] = int(report[f"guitar_{kind}_hits"]) + 1

            # --- 2. BASS (Locked to Guitar Open/Sustain Accents + Chord Downbeats) ---
            bass_positions = sorted(set(open_accent_positions) | ({0} if (bar_lo // SLOT) not in rest_set else set()) | ({8} if mid_bar_chord_change else set()))
            if blk.tier == "high" and not is_final_bar:
                # In high-drive choruses, reinforce Beat 2 / Beat 4 pedal if open accents were sparse
                for anchor in (4, 12):
                    if anchor in cell_map and anchor not in bass_positions and len(bass_positions) < 5:
                        bass_positions.append(anchor)
                bass_positions.sort()

            # Optional 8th-note passing/approach note ONLY at 4-bar phrase end or pre-entry when next bar changes root
            approach_pitch: int | None = None
            if (is_phrase_end or is_pre_entry) and not is_final_bar and (b + 1 < bars) and tiers[b + 1] != "silent":
                nxt_r, _, nxt_b_pc = _chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))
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
                nxt_pos = bass_positions[idx_b + 1] if idx_b + 1 < len(bass_positions) else BAR
                if pos < 8 < nxt_pos and mid_bar_chord_change:
                    nxt_pos = 8
                dur = 12 if (is_final_bar and pos == 0) else max(1, nxt_pos - pos)
                root_pc, _, bass_pc = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                use_pc = bass_pc if pos in (0, 8) else root_pc
                b_pitch = approach_pitch if (pos == 14 and approach_pitch is not None) else (28 + (use_pc - 28) % 12)
                is_primary = pos in open_accent_positions
                b_vel = int(np.clip(base_vel + (8 if pos == 0 else 5 if pos == 8 else 3 if is_primary else -5), 54, 114))
                out_notes.append(ArticulatedNote("bass", step, b_pitch, dur, b_vel, "open" if is_primary else "mute", 0.92, 0))

            # --- 3. DRUMS (Kick Locked to Riff Accents, Steady Section Cymbal, Verified Fills/Crashes Only) ---
            if is_final_bar:
                out_notes.append(ArticulatedNote("drums", bar_lo, KICK, 0, 112, "open", 1.0, 0))
                out_notes.append(ArticulatedNote("drums", bar_lo, CRASH, 0, 114, "open", 1.0, 0))
                report["section_crashes"] = int(report["section_crashes"]) + 1
                continue

            snare_positions = {4, 12}
            # Kick locks onto open/sustain riff accents that don't collide with snare backbeats (4, 12)
            kick_positions = {0}
            for pos in open_accent_positions:
                if pos not in snare_positions:
                    kick_positions.add(pos)
            if blk.tier == "low":
                kick_positions = {p for p in kick_positions if p in (0, 8)} or {0}
            elif blk.tier in ("mid", "solo") and len(kick_positions) > 3:
                kick_positions = set(sorted(kick_positions)[:3])
            elif blk.tier == "high":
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

            # Steady section-consistent cymbal pattern up to fill_start
            if blk.tier == "low":
                cym_cls, cym_steps = HAT, [0, 4, 8, 12]
            elif blk.tier == "mid":
                cym_cls, cym_steps = HAT, [0, 2, 4, 6, 8, 10, 12, 14]
            elif blk.tier == "solo":
                cym_cls, cym_steps = RIDE, [0, 2, 4, 6, 8, 10, 12, 14]
            else:  # "high" chorus
                cym_cls, cym_steps = OPEN_HAT, [0, 4, 8, 12]
            if bar_drop:
                # Thin drums on verified source drops (quarter-note hats + core kick anchors)
                cym_steps = [0, 4, 8, 12]
                kick_positions = {p for p in kick_positions if p in (0, 8)} or {0}
            elif bar_rise:
                # Drive 8th-note hats on verified source rises (keep snare/kick lock intact)
                if len(cym_steps) == 4:
                    cym_steps = [0, 2, 4, 6, 8, 10, 12, 14]
                if 8 not in kick_positions and 6 not in kick_positions:
                    kick_positions.add(8)

            for pos in cym_steps:
                if pos >= fill_start or (pos == 0 and has_entry_crash):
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

            # Pre-transition drum fill (hands leave hi-hat/ride onto snare & toms)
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

    # Optional H0 clean harmony-color voice: preserves major/minor 3rd without adding 3rds to distorted rhythm guitar.
    # Skips any slot where lead already sounds the 3rd (>=3 sixteenths), where rhythm already voices the 3rd,
    # or during silent/solo bars.
    if harmony_color_mode == "color_layer_v1":
        from .band_plan import CHORDS as PLANNER_CHORDS, CHORD_STEPS as PLANNER_CHORD_STEPS
        rhythm_pcs_by_slot: dict[int, set[int]] = defaultdict(set)
        for n in out_notes:
            if n.role == "rhythm":
                s0 = n.step // SLOT
                s1 = min(bars * 2 - 1, (n.step + max(1, n.dur) - 1) // SLOT)
                for sl in range(s0, s1 + 1):
                    rhythm_pcs_by_slot[sl].add(n.pitch % 12)
        lead_pc_dur_by_slot: dict[tuple[int, int], int] = defaultdict(int)
        for pos, pitch, dur in lead_notes:
            s0 = pos // SLOT
            s1 = min(bars * 2 - 1, (pos + max(1, dur) - 1) // SLOT)
            for sl in range(s0, s1 + 1):
                ov = min(pos + dur, (sl + 1) * SLOT) - max(pos, sl * SLOT)
                if ov > 0:
                    lead_pc_dur_by_slot[(sl, pitch % 12)] += ov

        color_added = 0
        color_skipped_lead = 0
        color_skipped_rhythm = 0
        for sl in range(bars * 2):
            b = sl // 2
            if sl in rest_set or tiers[b] in ("silent", "solo"):
                continue
            src_c = chords[sl] if sl < len(chords) else None
            if src_c is not None:
                c_root, c_tones = int(src_c.root), tuple(src_c.tones)
            elif planner_harmony is not None and sl < len(planner_harmony):
                p_root, p_qual = PLANNER_CHORDS[int(planner_harmony[sl])]
                c_root, c_tones = int(p_root), tuple(PLANNER_CHORD_STEPS[int(p_qual)])
            else:
                continue
            third_iv = 4 if (4 in c_tones and 3 not in c_tones) else (3 if (3 in c_tones and 4 not in c_tones) else None)
            if third_iv is None:
                continue
            third_pc = (c_root + third_iv) % 12
            if lead_pc_dur_by_slot.get((sl, third_pc), 0) >= 3:
                color_skipped_lead += 1
                continue
            if third_pc in rhythm_pcs_by_slot.get(sl, set()):
                color_skipped_rhythm += 1
                continue
            # Place clean upper-register 3rd cleanly in A3..G#4 (57..68), above power chords and below high lead
            p3 = 57 + (third_pc - 57) % 12
            lvl_b = float(levels[b])
            c_vel = int(np.clip(round(56 + 18 * lvl_b) - (4 if lead_bars[b] else 0), 48, 76))
            out_notes.append(ArticulatedNote("harmony_color", sl * SLOT, p3, 6, c_vel, "sustain", 0.88, 0))
            color_added += 1
        report["harmony_color_notes_added"] = color_added
        report["harmony_color_skipped_lead_has_3rd"] = color_skipped_lead
        report["harmony_color_skipped_rhythm_has_3rd"] = color_skipped_rhythm

    # Append solo notes if provided (supports both Note and ArticulatedNote)
    for sn in solo_notes:
        if isinstance(sn, ArticulatedNote):
            out_notes.append(sn)
        else:
            out_notes.append(ArticulatedNote(sn.role, sn.step, sn.pitch, sn.dur, sn.vel, "solo", 0.95, 0))
    if solo_notes:
        report["solo_notes_added"] = len(solo_notes)

    report["sections"] = section_cells_summary
    report["entry_bars_one_based"] = [b + 1 for b in entry_bars]
    report["tiers"] = tiers
    report["section_energy"] = role_energy_info
    if ranker_active:
        corrs = [r["density_bias_corr"] for r in ranker_records if r.get("density_bias_corr") is not None]
        switched = [r for r in ranker_records if r["switched_from_default"]]
        effective = [r for r in switched if r["effective_bgk_step_diffs_vs_default"] > 0]
        erased = [r for r in switched if r["effective_bgk_step_diffs_vs_default"] == 0]
        delta_key = "delta_bgk_attacks_per_bar" if (ranker_records and "delta_bgk_attacks_per_bar" in ranker_records[0]) else "delta_bgk_attacks"
        report["cell_ranker"] = {
            "scope": riff_cell_ranker_scope,
            "alpha_prior": float(riff_cell_ranker_alpha),
            "margin_tau": float(riff_cell_ranker_margin),
            "units_evaluated": len(ranker_records),
            "units_switched_from_default": len(switched),
            "units_effective_nonzero_diff": len(effective),
            "units_erased_by_bar_rules": len(erased),
            "mean_density_bias_corr": round(float(np.mean(corrs)), 4) if corrs else None,
            "mean_delta_bgk_attacks_per_bar": round(float(np.mean([r.get(delta_key, 0.0) for r in ranker_records])), 4) if ranker_records else 0.0,
            "records": ranker_records,
        }
    return out_notes, dict(report)


def build_phrased_solo(
    lead_notes: list[tuple[int, int, int]],
    chords: list,
    first_bar_one_based: int,
    solo_bars: int = 4,
) -> tuple[list[ArticulatedNote], dict[str, list[tuple[int, int]]]]:
    """Compose a breathing 4-bar call/response/build/resolution solo with slide, bend, and delayed vibrato.

    Uses fewer, purposefully phrased notes (~13 notes across 4 bars instead of mechanical 8th runs),
    preserving natural rests between phrases and leaving Beat 4 of Bar 4 open for the band re-entry pickup.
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

    def primary_chord_tones(step: int, lo: int = 60, hi: int = 79) -> list[int]:
        """Prefer stable triad/power chord tones (0, 3, 4, 7) over unstable extensions (8, 9, 10, 11)."""
        root, tones = chord_at(step)
        core = tuple(t for t in tones if t in (0, 3, 4, 7)) or tones
        out = [p for p in range(lo, hi + 1) if (p - root) % 12 in core]
        return out or [p for p in range(lo, hi + 1) if (p - root) % 12 == 0]

    # Fit local 7-note scale from primary chord tones across the solo window + preceding melody pitch classes
    pc_weights = np.zeros(12, dtype=float)
    for slot in range(start_step // SLOT, min(len(chords), end_step // SLOT + 1)):
        root, tones = chord_at(slot * SLOT)
        for t in tones:
            pc_weights[(root + t) % 12] += 2.0 if t in (0, 3, 4, 7) else 0.5
    preceding = [n for n in sorted(lead_notes) if max(0, start_step - 128) <= n[0] < start_step]
    if len(preceding) < 3:
        preceding = [n for n in sorted(lead_notes) if n[0] < start_step][-8:] or sorted(lead_notes)[:8]
    for _, p, d in preceding[-12:]:
        pc_weights[p % 12] += 0.5 * min(4, d)

    major = np.array([0, 2, 4, 5, 7, 9, 11])
    scale = set(max(((major + r) % 12 for r in range(12)), key=lambda pcs: pc_weights[pcs].sum()).tolist())

    def scale_tones(lo: int, hi: int) -> list[int]:
        return [p for p in range(lo, hi + 1) if p % 12 in scale]

    # Extract a short 3-note recognizable melodic/rhythmic motif from preceding vocal/lead
    motif_win = []
    for i in range(max(0, len(preceding) - 3), -1, -1):
        cand = preceding[i : i + 3]
        if len(cand) == 3 and cand[-1][0] - cand[0][0] <= 14 and len({n[1] % 12 for n in cand}) >= 2:
            motif_win = cand
            break
    if not motif_win:
        motif_win = preceding[-3:] if len(preceding) >= 3 else []

    if len(motif_win) == 3:
        gaps = [int(np.clip(motif_win[1][0] - motif_win[0][0], 2, 4)), int(np.clip(motif_win[2][0] - motif_win[1][0], 2, 4))]
        call_offsets = [0, gaps[0], min(8, gaps[0] + gaps[1])]
        intervals = [0, motif_win[1][1] - motif_win[0][1], motif_win[2][1] - motif_win[0][1]]
        start_anchor = min(primary_chord_tones(start_step, 67, 74), key=lambda q: abs(q - 71))
        raw_call = [int(np.clip(start_anchor + iv, 64, 76)) for iv in intervals]
    else:
        call_offsets = [0, 3, 7]
        raw_call = [67, 69, 71]

    # --- Bar 1: CALL (3 notes, lands on consonant chord tone around Beat 2.5-3, holds, then breathes Steps 13..15) ---
    call_notes: list[tuple[int, int, int, int, str]] = []  # (step, pitch, dur, vel, expr)
    for idx, (off, target_p) in enumerate(zip(call_offsets, raw_call)):
        st = start_step + off
        is_last = idx == len(call_offsets) - 1
        pool = primary_chord_tones(st, 64, 76) if (idx == 0 or is_last) else (scale_tones(64, 76) or primary_chord_tones(st, 64, 76))
        chosen_p = min(pool, key=lambda q: abs(q - target_p) + (12 if call_notes and q == call_notes[-1][1] else 0))
        if is_last:
            dur = max(4, 13 - off)  # Hold until step 13, leaving steps 13..15 (3 sixteenths) as natural breath!
            call_notes.append((st, chosen_p, dur, 102, "slide_vibrato"))
        else:
            nxt_off = call_offsets[idx + 1]
            call_notes.append((st, chosen_p, max(2, nxt_off - off), 94 + 3 * idx, "legato"))

    # --- Bar 2: RESPONSE (enters on step 2 after breath, answers higher, holds on Beat 3, breathes Steps 14..15) ---
    bar2 = start_step + BAR
    resp_offsets = [2, 5, 8]
    resp_targets = [call_notes[0][1] + 2, call_notes[1][1] + 3, min(77, max(call_notes[-1][1] + 2, 72))]
    resp_notes: list[tuple[int, int, int, int, str]] = []
    for idx, (off, target_p) in enumerate(zip(resp_offsets, resp_targets)):
        st = bar2 + off
        is_last = idx == len(resp_offsets) - 1
        pool = primary_chord_tones(st, 65, 78) if is_last else (scale_tones(65, 78) or primary_chord_tones(st, 65, 78))
        prev_p = resp_notes[-1][1] if resp_notes else call_notes[-1][1]
        chosen_p = min(pool, key=lambda q: abs(q - target_p) + (12 if q == prev_p else 0))
        if is_last:
            resp_notes.append((st, chosen_p, 6, 105, "vibrato"))  # Steps 8..14, leaving steps 14..15 breath!
        else:
            resp_notes.append((st, chosen_p, resp_offsets[idx + 1] - off, 95 + 4 * idx, "legato"))

    # --- Bar 4 Target first so Bar 3 builds purposefully across >=7 semitones (no 2-note C5-B4 oscillation!) ---
    bar3 = start_step + 2 * BAR
    bar4 = start_step + 3 * BAR
    bar4_root, _ = chord_at(bar4)
    res_pool = primary_chord_tones(bar4, 73, 80)
    resolved = min(res_pool, key=lambda q: (0 if (q - bar4_root) % 12 in (0, 7) else 1, abs(q - 76)))

    # --- Bar 3: MELODIC CLIMB (5 notes with rhythmic acceleration: quarter -> dotted-8th -> 8ths, strictly ascending!) ---
    climb_offsets = [0, 4, 7, 10, 13]
    climb_pool = sorted(set(scale_tones(max(64, resolved - 11), resolved - 1)) | set(primary_chord_tones(bar3, max(64, resolved - 11), resolved - 1)))
    if len(climb_pool) < 5:
        climb_pool = list(range(resolved - 9, resolved))
    selected_climb = [climb_pool[min(len(climb_pool) - 1, round(i * (len(climb_pool) - 1) / 4))] for i in range(5)]
    # Enforce strict monotonic ascent where possible so the line drives unmistakably toward `resolved`
    for i in range(1, 5):
        if selected_climb[i] <= selected_climb[i - 1]:
            higher = [p for p in climb_pool if p > selected_climb[i - 1]]
            if higher:
                selected_climb[i] = higher[0]
    climb_notes: list[tuple[int, int, int, int, str]] = []
    for idx, (off, p) in enumerate(zip(climb_offsets, selected_climb)):
        nxt_off = climb_offsets[idx + 1] if idx + 1 < len(climb_offsets) else 16
        expr = "slide" if idx == 2 else "legato"
        climb_notes.append((bar3 + off, p, nxt_off - off, 94 + 3 * idx, expr))

    # --- Bar 4: CLIMAX BEND + SUSTAINED VIBRATO RESOLUTION (Beats 1-3 = 11 steps; Beat 4 open for band pickup/fill!) ---
    # Optional gentle step-down release on step 11..13 only if Bar 5 chord differs, else pure 11-step singing hold
    res_notes = [(bar4, resolved, 11, 114, "bend_vibrato")]

    all_events = call_notes + resp_notes + climb_notes + res_notes
    solo_articulated: list[ArticulatedNote] = []
    curves: list[tuple[int, int]] = []

    for st, pitch, dur, vel, expr in all_events:
        gate = 0.96 if expr in ("legato", "slide") else 0.94
        solo_articulated.append(ArticulatedNote("guitar_feature", st, pitch, dur, vel, "solo", gate, 0))
        t0 = st * TICKS_PER_STEP
        t1 = t0 + max(1, int(round(dur * TICKS_PER_STEP * gate)))
        span = t1 - t0

        if expr == "slide" and span > 40:
            # Quick 1-semitone slide-in over ~55 ticks
            glide = min(60, span // 3)
            curves.extend([
                (t0, -3200),
                (t0 + glide // 2, -1100),
                (t0 + glide, 0),
                (t1 - 1, 0),
            ])
        elif expr == "slide_vibrato" and span >= TICKS_PER_BEAT:
            glide = min(75, span // 5)
            curves.extend([(t0, -3400), (t0 + glide // 2, -1000), (t0 + glide, 0)])
            vib_start = t0 + TICKS_PER_BEAT // 2
            step_tk = max(12, TICKS_PER_BEAT // 20)
            for tk in range(vib_start, t1 - step_tk, step_tk):
                phase = (tk - vib_start) / TICKS_PER_BEAT
                amp = 320 * min(1.0, phase * 2.2)
                curves.append((tk, int(round(amp * np.sin(2.0 * np.pi * 3.2 * phase)))))
            curves.append((t1 - 1, 0))
        elif expr == "vibrato" and span >= TICKS_PER_BEAT:
            curves.append((t0, 0))
            vib_start = t0 + TICKS_PER_BEAT // 2
            step_tk = max(12, TICKS_PER_BEAT // 20)
            for tk in range(vib_start, t1 - step_tk, step_tk):
                phase = (tk - vib_start) / TICKS_PER_BEAT
                amp = 360 * min(1.0, phase * 2.5)
                curves.append((tk, int(round(amp * np.sin(2.0 * np.pi * 3.4 * phase)))))
            curves.append((t1 - 1, 0))
        elif expr == "bend_vibrato" and span >= TICKS_PER_BEAT:
            # Smooth whole-step / half-step expressive bend-up into climax pitch + delayed singing vibrato
            bend_start = -4096  # 1 semitone smooth bend up into target pitch
            rise = min(int(TICKS_PER_BEAT * 0.48), span // 3)
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                curves.append((t0 + int(round(frac * rise)), int(round(bend_start * ((1.0 - frac) ** 2)))))
            vib_start = t0 + rise + TICKS_PER_BEAT // 3
            step_tk = max(12, TICKS_PER_BEAT // 20)
            for tk in range(vib_start, t1 - step_tk, step_tk):
                phase = (tk - vib_start) / TICKS_PER_BEAT
                amp = 440 * min(1.0, phase * 2.0)
                curves.append((tk, int(round(amp * np.sin(2.0 * np.pi * 3.3 * phase)))))
            curves.append((t1 - 1, 0))
        else:
            curves.append((t0, 0))

    return solo_articulated, {"guitar_feature": curves}


def write_articulated_notes_midi(
    path,
    notes: list[ArticulatedNote],
    tempo: int,
    *,
    bars: int,
    programs: dict[str, int] | None = None,
    pitch_curves: dict[str, list[tuple[int, int]]] | None = None,
) -> None:
    """Write ArticulatedNote list with tick-precise gate, deterministic chord strum, and optional pitchwheel curves."""
    programs = MODE_E_PROGRAMS if programs is None else {**MODE_E_PROGRAMS, **programs}
    midi = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    midi.add_track().extend([MetaMessage("time_signature"), MetaMessage("set_tempo", tempo=bpm2tempo(tempo))])
    total = bars * N_POS * TICKS_PER_STEP
    roles_order = ["lead", "bass", "rhythm", "drums"]
    if any(n.role == "harmony_color" for n in notes):
        roles_order.append("harmony_color")
    if any(n.role == "guitar_feature" for n in notes):
        roles_order.append("guitar_feature")

    for role in roles_order:
        track = MidiTrack()
        midi.tracks.append(track)
        track.name = role
        channel = MODE_E_CHANNELS[role]
        if role in programs:
            track.append(Message("program_change", channel=channel, program=programs[role]))
        timeline: list[tuple[int, int, Message]] = []
        next_start: dict[int, int] = {}
        role_notes = [n for n in notes if n.role == role]
        for n in reversed(sorted(role_notes, key=lambda item: (item.step * TICKS_PER_STEP + item.tick_offset, item.pitch, item.dur))):
            drum = role == "drums"
            pitch = class_to_gm(n.pitch) if drum else n.pitch
            start = min(total - 1, n.step * TICKS_PER_STEP + (0 if drum else max(0, int(n.tick_offset))))
            raw_len = (TICKS_PER_STEP // 2) if drum else max(1, int(round(n.dur * TICKS_PER_STEP * float(n.gate))))
            end = min(start + raw_len, next_start.get(pitch, total), total)
            if start >= end:
                continue
            timeline.append((start, 2, Message("note_on", channel=channel, note=pitch, velocity=int(n.vel))))
            timeline.append((end, 0, Message("note_off", channel=channel, note=pitch, velocity=0)))
            next_start[pitch] = start

        if pitch_curves and role in pitch_curves:
            for tick, bend_val in pitch_curves[role]:
                if 0 <= tick <= total:
                    timeline.append((int(tick), 1, Message("pitchwheel", channel=channel, pitch=int(np.clip(bend_val, -8192, 8191)))))

        previous = 0
        for tick, _order, msg in sorted(timeline, key=lambda item: (item[0], item[1])):
            track.append(msg.copy(time=max(0, tick - previous)))
            previous = max(previous, tick)
        track.append(MetaMessage("end_of_track", time=max(0, total - previous)))

    midi.save(path)
