"""Polyphonic physical string/fret chord placement and riff-context pick/mute planner for rhythm guitar.

Addresses the "keyboard-like rhythm guitar" limitation without changing soundfonts, amp, mix, or training
new checkpoints:
1. Polyphonic string/fret planner: assigns simultaneous power-chord / triad notes to strictly distinct,
   physically reachable guitar strings (standard tuning E2-A2-D3-G3-B3-E4, fret span <= 4, smooth hand
   travel via DP). Unplayable chords are counted and cleanly fall back to their existing behavior.
2. Context-aware pick & mute planner:
   - Heavy accents / downbeats / sustains -> downward pick sweep (low-to-high physical strings, heavy root).
   - Fast repeated chugs (<= 2 16th steps) -> alternate picking (upstroke on off-beats with reversed
     high-to-low string sweep and lighter velocity contour).
   - Explicit open -> palm-mute string-stop cutoff timing before muted hits land.
   - Controlled phrase-ending sustain or dead-stop rest without random timing jitter.
   - Preserves 100% of pitches, primary beat steps (in playing-only mode), lead, bass, drums, solo, and tempo.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from typing import Any

import numpy as np

from .tab_performance import TUNING

# Standard 6-string guitar open pitches: index 0 -> string 1 (E4=64), ..., index 5 -> string 6 (E2=40)
MAX_RHYTHM_FRET = 17
MAX_FRET_SPAN = 4
TICKS_PER_BEAT = 480
TICKS_PER_STEP = 120


def enumerate_chord_grips(
    pitches_asc: tuple[int, ...],
    *,
    tuning: tuple[int, ...] = TUNING,
    max_fret: int = MAX_RHYTHM_FRET,
    max_span: int = MAX_FRET_SPAN,
) -> list[tuple[tuple[tuple[int, int], ...], float, float]]:
    """Enumerate physically playable distinct-string grips for a sorted ascending pitch tuple.

    Returns list of `(grip, static_cost, hand_fret)` where `grip` is a tuple of `(string_1based, fret)`
    aligned 1-to-1 with `pitches_asc` (`string_1based` in 1..6, 6=low E2, 1=high E4).
    Enforces:
      - Strictly distinct strings (0 string collisions).
      - Monotonic string order: lower pitches sit on thicker (higher-numbered) strings so a single
        continuous pick sweep crosses the chord ergonomically (`s_0 > s_1 > ... > s_{m-1}`).
      - Non-open frets within `max_span` (<= 4 frets).
    """
    m = len(pitches_asc)
    if m == 0 or m > len(tuning):
        return []

    # Candidate string indices (0=string 1 high E4 .. 5=string 6 low E2); descending indices = low-to-high strings
    # For m pitches ascending, choose m distinct string indices strictly descending: idx_0 > idx_1 > ... > idx_{m-1}
    results: list[tuple[tuple[tuple[int, int], ...], float, float]] = []
    for str_comb in combinations(range(len(tuning)), m):
        # Assign lowest pitch to highest string index (thickest string), highest pitch to lowest string index
        str_desc = tuple(reversed(str_comb))
        frets = tuple(int(p - tuning[s_idx]) for p, s_idx in zip(pitches_asc, str_desc))
        if any(f < 0 or f > max_fret for f in frets):
            continue
        nz = [f for f in frets if f > 0]
        if nz and (max(nz) - min(nz)) > max_span:
            continue

        # Ergonomic static cost:
        # 1) Strongly prefer adjacent strings (zero skipped strings inside a power chord)
        skipped = sum((str_desc[i] - str_desc[i + 1] - 1) for i in range(m - 1))
        # 2) Prefer lower rhythm-guitar neck positions (frets 0..9), mild bonus for open low E/A/D power chords
        hand_fret = float(np.mean(nz)) if nz else 0.0
        span = float(max(nz) - min(nz)) if nz else 0.0
        n_open = sum(1 for f in frets if f == 0)
        # Prefer bass strings (6-5-4 / 5-4-3) for heavy rhythm weight
        low_string_bonus = -0.15 if str_desc[0] >= 4 else 0.0
        static_cost = (
            1.40 * skipped
            + 0.10 * hand_fret
            + 0.12 * max(0.0, span - 2.0)
            - 0.22 * min(2, n_open)
            + low_string_bonus
        )
        grip = tuple((s_idx + 1, f) for s_idx, f in zip(str_desc, frets))
        results.append((grip, float(static_cost), hand_fret))

    results.sort(key=lambda x: x[1])
    return results


def plan_polyphonic_string_frets(
    clusters: list[tuple[int, tuple[int, ...]]],
    *,
    tuning: tuple[int, ...] = TUNING,
) -> tuple[list[tuple[tuple[int, int], ...] | None], dict[str, Any]]:
    """Solve minimum-neck-travel DP across chord clusters for physically playable distinct-string grips.

    `clusters`: list of `(step, sorted_unique_pitches_asc)`.
    Returns `(assigned_grips, stats)` where `assigned_grips[i]` is `None` if chord `i` is unplayable
    (triggers clean fallback to existing behavior and increments `unplayable_chords_fallback`).
    """
    n = len(clusters)
    if n == 0:
        return [], {
            "total_chords": 0, "playable_chords": 0, "unplayable_chords_fallback": 0,
            "string_collisions": 0, "max_fret_span": 0, "mean_hand_shift_frets": 0.0,
            "p95_hand_shift_frets": 0.0, "open_string_chords": 0, "string_usage_counts": {},
        }

    cand_lists = [enumerate_chord_grips(pitches, tuning=tuning) for _, pitches in clusters]
    assigned: list[tuple[tuple[int, int], ...] | None] = [None] * n

    # Run Viterbi DP over playable indices (skipping unplayable chords while preserving last hand position)
    playable_idxs = [i for i, c in enumerate(cand_lists) if c]
    if playable_idxs:
        # DP states at step k over cand_lists[playable_idxs[k]]
        dp_cost = [c[1] for c in cand_lists[playable_idxs[0]]]
        backptrs: list[list[int]] = []
        for k in range(1, len(playable_idxs)):
            prev_cands = cand_lists[playable_idxs[k - 1]]
            cur_cands = cand_lists[playable_idxs[k]]
            step_gap = max(1, clusters[playable_idxs[k]][0] - clusters[playable_idxs[k - 1]][0])
            # Shifts across long rests cost less than rapid back-to-back jumps
            shift_scale = 1.0 if step_gap <= 8 else 0.45
            new_cost = []
            bp = []
            for grip_c, s_cost, h_c in cur_cands:
                best_j = 0
                best_v = 1e9
                for j, (_, _, h_p) in enumerate(prev_cands):
                    dh = abs(h_c - h_p)
                    trans = shift_scale * (0.24 * dh + 0.40 * max(0.0, dh - 4.0))
                    v = dp_cost[j] + trans + s_cost
                    if v < best_v:
                        best_v = v
                        best_j = j
                new_cost.append(best_v)
                bp.append(best_j)
            dp_cost = new_cost
            backptrs.append(bp)

        cur_j = int(np.argmin(dp_cost))
        chosen_js = [cur_j]
        for bp in reversed(backptrs):
            cur_j = bp[cur_j]
            chosen_js.append(cur_j)
        chosen_js.reverse()
        for k, j in enumerate(chosen_js):
            assigned[playable_idxs[k]] = cand_lists[playable_idxs[k]][j][0]

    # Collect strict physical verification stats
    collisions = 0
    max_span_obs = 0
    open_chords = 0
    string_counts: dict[int, int] = defaultdict(int)
    hand_positions: list[float] = []
    for grip in assigned:
        if grip is None:
            continue
        strs = [s for s, _ in grip]
        if len(strs) != len(set(strs)):
            collisions += 1
        frets = [f for _, f in grip]
        nz = [f for f in frets if f > 0]
        if nz:
            max_span_obs = max(max_span_obs, max(nz) - min(nz))
            hand_positions.append(float(np.mean(nz)))
        else:
            hand_positions.append(0.0)
        if any(f == 0 for f in frets):
            open_chords += 1
        for s in strs:
            string_counts[s] += 1

    shifts = [abs(hand_positions[i] - hand_positions[i - 1]) for i in range(1, len(hand_positions))]
    return assigned, {
        "total_chords": n,
        "playable_chords": len(playable_idxs),
        "unplayable_chords_fallback": n - len(playable_idxs),
        "string_collisions": collisions,
        "max_fret_span": int(max_span_obs),
        "mean_hand_shift_frets": round(float(np.mean(shifts)), 2) if shifts else 0.0,
        "p95_hand_shift_frets": round(float(np.percentile(shifts, 95)), 2) if shifts else 0.0,
        "open_string_chords": open_chords,
        "string_usage_counts": {f"string_{k}": int(v) for k, v in sorted(string_counts.items())},
    }


def apply_rhythm_guitar_performance_v1(
    notes: list[Any],
    *,
    tiers: list[str],
    tempo: int,
    bars: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Apply polyphonic string/fret placement and riff-context pick/mute planning ONLY to `role == 'rhythm'`.

    Guarantees:
      - Non-rhythm notes (lead, bass, drums, harmony_color, guitar_feature) are returned 100% untouched.
      - Every rhythm note preserves its EXACT `step` and `pitch` (100% pitch & primary onset preservation).
      - Unplayable chords fall back untouched to their existing timing/velocity/gate.
      - Zero random timing jitter; all strum/pick/mute timings are deterministic and tempo-scaled (ms -> ticks).
    """
    rhythm_by_step: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(notes):
        if n.role == "rhythm":
            rhythm_by_step[int(n.step)].append(idx)

    ordered_steps = sorted(rhythm_by_step.keys())
    if not ordered_steps:
        return list(notes), {"total_chords": 0, "playable_chords": 0, "unplayable_chords_fallback": 0}

    # Prepare deduplicated sorted pitch tuples per attack step for polyphonic string/fret planning
    cluster_inputs: list[tuple[int, tuple[int, ...]]] = []
    cluster_note_idxs: list[list[int]] = []
    for st in ordered_steps:
        idxs = sorted(rhythm_by_step[st], key=lambda k: notes[k].pitch)
        # Keep unique pitches in ascending order (mode E already produces unique chord tones per step)
        seen_p = set()
        uniq_idxs = []
        for k in idxs:
            if notes[k].pitch not in seen_p:
                seen_p.add(notes[k].pitch)
                uniq_idxs.append(k)
        cluster_note_idxs.append(uniq_idxs)
        cluster_inputs.append((st, tuple(int(notes[k].pitch) for k in uniq_idxs)))

    grips, fret_stats = plan_polyphonic_string_frets(cluster_inputs)

    # Convert physical millisecond pick-sweep durations into MIDI ticks at the song's tempo
    ticks_per_ms = (TICKS_PER_BEAT * max(40.0, float(tempo))) / 60000.0
    out = list(notes)

    pick_counts = {"downstroke": 0, "upstroke": 0, "fallback": 0}
    stroke_plan = []
    open_to_mute_stops: list[dict[str, Any]] = []
    phrase_end_releases = 0
    phrase_end_sustains = 0
    strum_spreads_ms: dict[str, list[float]] = defaultdict(list)
    down_vels: list[int] = []
    up_vels: list[int] = []

    prev_pick = "down"
    prev_step = -99

    for ci, (st, idxs, grip) in enumerate(zip(ordered_steps, cluster_note_idxs, grips)):
        b = st // 16
        pos = st % 16
        tier = tiers[b] if 0 <= b < len(tiers) else "mid"
        is_phrase_end = ((b + 1) % 4 == 0)
        is_final_bar = (b == bars - 1)
        next_step = ordered_steps[ci + 1] if ci + 1 < len(ordered_steps) else (bars * 16)
        next_kind = notes[cluster_note_idxs[ci + 1][0]].kind if ci + 1 < len(ordered_steps) else "none"
        kind = notes[idxs[0]].kind
        prev_gap = st - prev_step
        next_gap = next_step - st

        if grip is None:
            pick_counts["fallback"] += 1
            stroke_plan.append({"step": st, "pick": "down", "palm_muted": kind == "mute"})
            prev_pick = "down"
            prev_step = st
            continue

        # 1. Context-driven pick direction:
        #    - Heavy accents / downbeats (pos 0, 8), sustains, or spaced attacks (prev_gap >= 3) -> downstroke
        #    - Fast repeated chugs/runs (prev_gap <= 2) on off-beats following a downstroke -> upstroke
        is_last_in_bar = (ci + 1 == len(ordered_steps)) or (ordered_steps[ci + 1] // 16 > b)
        if kind == "sustain" or pos in (0, 8) or prev_gap >= 3 or (is_final_bar and is_last_in_bar):
            pick = "down"
        elif prev_gap == 1:
            # Strict alternate picking on 16th-note runs
            pick = "up" if prev_pick == "down" else "down"
        elif prev_gap == 2 and (pos % 4 != 0) and prev_pick == "down":
            # Crisp alternate-picked upstroke on fast off-beat 8th-note repeats
            pick = "up"
        else:
            pick = "down"

        pick_counts["downstroke" if pick == "down" else "upstroke"] += 1
        stroke_plan.append({"step": st, "pick": pick, "palm_muted": kind == "mute"})

        # 2. Physical string-sweep timing (tempo-scaled ms per string gap) & velocity shaping:
        #    - Downstroke: sweeps low-to-high strings (grip order: thickest string first)
        #    - Upstroke:   sweeps high-to-low strings (reversed grip order: thinnest string first)
        m = len(idxs)
        if pick == "down":
            if kind == "sustain" or is_final_bar:
                ms_per_str = 8.0 if (tier == "low" or next_gap >= 6) else 6.5
                vel_bias = +3
                vel_decay = 3
            elif kind == "mute":
                ms_per_str = 3.2
                vel_bias = +1 if pos % 4 == 0 else -1
                vel_decay = 8
            else:  # open accented downstroke
                ms_per_str = 5.2 if pos in (0, 8) else 4.4
                vel_bias = +3 if pos in (0, 8) else +1
                vel_decay = 4
            order_pairs = list(enumerate(zip(idxs, grip)))  # low-to-high
        else:  # upstroke!
            ms_per_str = 2.4 if kind == "mute" else 3.2
            vel_bias = -10 if kind == "mute" else -8
            vel_decay = 3
            # Reversed physical string order: high-to-low pick travel!
            order_pairs = list(enumerate(reversed(list(zip(idxs, grip)))))

        # 3. Explicit mute/sustain release timing (`gate`):
        #    - Open/sustain -> palm mute transition: explicit string-stop cutoff before the palm settles
        #    - Phrase ending last hit (pos >= 12): controlled sustain on low/final bar, crisp dead-stop breath on high/mid
        base_gate = float(notes[idxs[0]].gate)
        new_gate = base_gate
        choke_transition = False

        if kind in ("open", "sustain") and next_kind == "mute" and next_gap <= 6:
            # Explicit string-stop release ~40-65 ms before the palm-mute hit lands!
            stop_margin_ticks = max(14, round(42.0 * ticks_per_ms))
            span_ticks = max(1, int(notes[idxs[0]].dur) * TICKS_PER_STEP)
            target_gate = max(0.58, min(0.84, (span_ticks - stop_margin_ticks) / float(span_ticks)))
            new_gate = min(base_gate, target_gate)
            choke_transition = True
            open_to_mute_stops.append({
                "bar_1based": b + 1,
                "step": st,
                "next_mute_step": next_step,
                "strings": [s for s, _ in grip],
                "frets": [f for _, f in grip],
                "gate_before": round(base_gate, 3),
                "gate_after": round(new_gate, 3),
                "stop_before_mute_ms": round(((1.0 - new_gate) * span_ticks) / ticks_per_ms, 1),
            })
        elif is_phrase_end and is_last_in_bar and pos >= 12 and not is_final_bar:
            if tier == "low" or kind == "sustain":
                new_gate = max(base_gate, 0.96)
                phrase_end_sustains += 1
            else:
                # Deliberate phrase-ending string stop/breath before next 4-bar downbeat
                new_gate = min(base_gate, 0.72)
                phrase_end_releases += 1
        elif kind == "mute" and pick == "up":
            # Slightly drier upstroke chug release for tight alternate-picking definition
            new_gate = min(base_gate, 0.42 if notes[idxs[0]].dur >= 2 else 0.54)

        # Compute tick offsets along physical string gaps (clamped strictly inside the note's own span!)
        max_offset = max(0, min(32, int(round(notes[idxs[0]].dur * TICKS_PER_STEP * new_gate * 0.35))))
        first_string = order_pairs[0][1][1][0]
        applied_offsets = []
        for rank_i, (orig_idx, (s_num, _fret)) in order_pairs:
            str_dist = abs(s_num - first_string)
            raw_off = int(round(str_dist * ms_per_str * ticks_per_ms))
            off_ticks = min(max_offset, max(0, raw_off))
            applied_offsets.append(off_ticks)

            n_old = notes[orig_idx]
            v_new = int(np.clip(int(n_old.vel) + vel_bias - vel_decay * rank_i, 38, 122))
            # Slightly trim gate on delayed strings so chord releases stay aligned at note_off
            out[orig_idx] = replace(n_old, vel=v_new, gate=round(float(new_gate), 4), tick_offset=off_ticks)
            if rank_i == 0:
                (down_vels if pick == "down" else up_vels).append(v_new)

        if len(applied_offsets) >= 2:
            spread_ms = (max(applied_offsets) - min(applied_offsets)) / ticks_per_ms
            strum_spreads_ms[f"{pick}_{kind}"].append(spread_ms)

        prev_pick = pick
        prev_step = st

    report = {
        "mode": "tab_pick_v1",
        "tempo_bpm": int(tempo),
        "pitch_and_primary_onset_preserved": True,
        "random_jitter_used": False,
        "fretboard": fret_stats,
        "pick_counts": pick_counts,
        "stroke_plan": stroke_plan,
        "mean_primary_vel_downstroke": round(float(np.mean(down_vels)), 2) if down_vels else None,
        "mean_primary_vel_upstroke": round(float(np.mean(up_vels)), 2) if up_vels else None,
        "down_minus_up_vel": round(float(np.mean(down_vels) - np.mean(up_vels)), 2) if (down_vels and up_vels) else None,
        "strum_spread_ms_by_type": {k: round(float(np.mean(v)), 2) for k, v in sorted(strum_spreads_ms.items())},
        "open_to_mute_choke_count": len(open_to_mute_stops),
        "open_to_mute_stop_ms_median": round(float(np.median([x["stop_before_mute_ms"] for x in open_to_mute_stops])), 1)
        if open_to_mute_stops else None,
        "open_to_mute_samples": open_to_mute_stops[:8],
        "phrase_end_releases": phrase_end_releases,
        "phrase_end_sustains": phrase_end_sustains,
        "renderer_capability_disclosure": {
            "audibly_rendered_by_current_engine": [
                "downstroke_vs_upstroke_string_onset_order_and_sweep_ms",
                "downstroke_vs_upstroke_velocity_contour",
                "open_to_mute_explicit_string_stop_timing_and_mute_routing",
                "phrase_ending_sustain_vs_rest_release",
            ],
            "not_audibly_distinguished_by_current_sf2_npz": [
                "same_pitch_timbre_difference_across_different_strings_or_frets (EGuitarFSBS-dist2 & palm_mutes.npz are pitch-indexed, not string/fret-indexed)",
                "separate_recorded_upstroke_vs_downstroke_pick_attack_transient_sample",
                "per_string_independent_sympathetic_resonance_or_fret_noise",
            ],
        },
    }
    return out, report
