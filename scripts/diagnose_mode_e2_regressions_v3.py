"""Stage 3 Diagnosis: Root-cause decomposition of Mode E2 score regressions vs Mode E.

Part A (Observational on existing 48 paired 8-bar outputs from arrangement_integration_eval_v2):
  - ZERO tuning, ZERO threshold selection on the 48 groups.
  - Per-slot & per-role diagnosis of:
    1) root_and_major_minor_accuracy (-0.0359): trace every lost/gained half-bar slot to
       (a) <=64 register cap dropping the 10th color tone in low/sustain bars,
       (b) multicue tier shift (low <-> mid/high),
       (c) RIFF_CELLS[1] bar_b (8, open, dur=4 < 6) dropping sustain color tone, or
       (d) other voicing / inference ambiguity.
    2) bar_activity_correlation (-0.0483): decompose bar activity by role (drums, bass, harmony),
       compare Mode E vs Mode E2 tiers & attack-count variance across bars 1..8.
    3) accent_f1 (-0.0115): decompose TP/FP/FN per role (drums, bass, harmony) and separate
       missing-attack-step changes (RIFF_CELLS / lead_tail_busy deletion) from velocity-vs-median shifts.

Part B (Causal single-factor ablations strictly on independent motif_dev songs):
  - Tests each E2 mechanism one at a time on top of Mode E across multiple 8-bar windows
    of motif_dev (Depeche Mode, Buddy Holly, Hall & Oates), strictly OUTSIDE the 70 screened groups.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

from prepare_screened_bundle import generated_spec, restore_reference
from run_integration_eval_v1 import CLEAN_CKPT, H, METRICS, PKG, PREV_SCORES
from run_v3_symbolic_evaluation import MOTIF_DEV_SONGS
from score_screened_midi import load_condition, quality, score_case
from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import cohesive_v2 as cv2
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import STEPS, monophonic
from songgen.cover.character import source_harmony, track_pitch_events
from songgen.cover.pilot_data import read_parts, read_parts_for_window
from songgen.cover.prototype import PROGRAMS

V2_OUT = H / "outputs/arrangement_integration_eval_v2"
OUT = H / "outputs/arrangement_integration_eval_v3"


def role_activity_and_accents(midi_path: Path, bars: int = 8) -> dict:
    """Exact per-role decomposition matching score_screened_midi.load_condition."""
    raw = midi_path.read_bytes()
    midi, parts = MidiFile(midi_path), read_parts(raw)
    end = bars * 16
    attacks_by_role = {"drums": set(), "bass": set(), "harmony": set()}
    accents_by_role = {"drums": set(), "bass": set(), "harmony": set()}
    vel_by_role_step = {"drums": defaultdict(list), "bass": defaultdict(list), "harmony": defaultdict(list)}
    medians = {}
    for key, notes in parts.items():
        _, channel, program, _ = key
        role = "drums" if channel == 9 else "bass" if 32 <= program <= 39 else "harmony"
        for step, _, _ in notes:
            if 0 <= step < end:
                attacks_by_role[role].add(step)
        vels = [(round(4 * tick / midi.ticks_per_beat), velocity)
                for tick, _, _, velocity in track_pitch_events(midi, key)]
        vels = [(step, vel) for step, vel in vels if 0 <= step < end]
        if vels:
            med = float(np.median([v for _, v in vels]))
            medians[f"{role}_t{key[0]}"] = med
            for step, vel in vels:
                vel_by_role_step[role][step].append(vel)
                if vel > med:
                    accents_by_role[role].add(step)
    per_bar = {
        role: np.bincount([s // 16 for s in steps], minlength=bars).tolist()
        for role, steps in attacks_by_role.items()
    }
    total_bar = [per_bar["drums"][b] + per_bar["bass"][b] + per_bar["harmony"][b] for b in range(bars)]
    return {
        "attacks_by_role": attacks_by_role,
        "accents_by_role": accents_by_role,
        "vel_by_role_step": vel_by_role_step,
        "per_bar_by_role": per_bar,
        "total_per_bar": total_bar,
        "medians": medians,
        "parts": parts,
        "midi": midi,
    }


def diagnose_48_existing_pairs() -> dict:
    v2_paired = json.loads((V2_OUT / "paired_scores_A_vs_B_v2.json").read_text(encoding="utf-8"))
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}

    planner = band_cover.load_planner(CLEAN_CKPT)

    # 1) Major/Minor slot-level attribution
    mm_lost_reasons = Counter()
    mm_gained_reasons = Counter()
    mm_slot_examples = []

    # 2) Activity correlation role-level attribution
    tier_diff_songs = 0
    tier_diff_bars_total = 0
    act_role_corrs = {"A": defaultdict(list), "B": defaultdict(list)}
    act_std_stats = {"A": [], "B": [], "ref": []}
    act_song_breakdown = []

    # 3) Accent F1 role-level & mechanism attribution
    accent_role_stats = {
        role: {"A_tp": 0, "A_fp": 0, "A_fn": 0, "B_tp": 0, "B_fp": 0, "B_fn": 0,
               "lost_attack_absent_in_B": 0, "lost_attack_present_below_median": 0,
               "gained_attack_new_in_B": 0, "gained_attack_present_crossed_median": 0}
        for role in ("drums", "bass", "harmony")
    }

    for case in v2_paired["cases"]:
        gk = case["id"]
        safe = gk.replace(":", "_")
        gdir = V2_OUT / "screened_8bar_midis" / safe
        ref_mid = gdir / "reference_restored.mid"
        mid_a = gdir / "A_modeE.mid"
        mid_b = gdir / "B_modeE2.mid"
        bars = int(case["window"]["bars"])
        start_bar = int(case["window"]["start_bar"])

        # Re-extract source context to know exact tiers & chords (read-only)
        src_path = PKG / manifest[gk]["midi_file"]
        raw = src_path.read_bytes()
        parts_src, _ = read_parts_for_window(raw, start_bar, bars)
        lead_key, _ = band_cover.select_lead_key_for_window(parts_src, None, start_bar, bars)
        all_lead = monophonic(parts_src[lead_key])
        s0 = (start_bar - 1) * 16
        win_lead = [(p - s0, pt, min(d, s0 + bars * 16 - p)) for p, pt, d in all_lead if s0 <= p < s0 + bars * 16]
        window_parts = sa.slice_parts(parts_src, start_bar - 1, bars)
        src_chords = source_harmony(None, window_parts, lead_key, bars * 2, use_markers=False)
        counts = sa.bar_activity(window_parts, lead_key, bars)
        levels, flat = sa.activity_levels(counts, full_song=False)
        _, tiers_e, _ = cb.segment_musical_sections(levels, counts, flat, bars, full_song=False)
        comp_lvl, mc_info = cv2.compute_multicue_section_energy(
            counts, levels, win_lead, src_chords, bars,
            window_parts=window_parts, lead_key=lead_key, full_song=False,
        )
        _, tiers_e2, _ = cv2.segment_sections_v2(
            comp_lvl, counts, flat, bars, full_song=False,
            narrow_band_source=bool(mc_info.get("narrow_band_source", False)),
        )
        n_bar_tier_diffs = sum(1 for a, b in zip(tiers_e, tiers_e2) if a != b)
        if n_bar_tier_diffs:
            tier_diff_songs += 1
            tier_diff_bars_total += n_bar_tier_diffs

        ref_info = role_activity_and_accents(ref_mid, bars)
        a_info = role_activity_and_accents(mid_a, bars)
        b_info = role_activity_and_accents(mid_b, bars)

        # --- (1) Major/Minor slot-level check ---
        ref_ch = source_harmony(ref_info["midi"], ref_info["parts"], None, bars * 2, use_markers=False)
        a_ch = source_harmony(a_info["midi"], a_info["parts"], None, bars * 2, use_markers=False)
        b_ch = source_harmony(b_info["midi"], b_info["parts"], None, bars * 2, use_markers=False)

        for slot in range(bars * 2):
            rc, ac, bc = ref_ch[slot], a_ch[slot], b_ch[slot]
            if rc is None or quality(rc) is None:
                continue
            a_hit = (ac is not None and ac.root == rc.root and quality(ac) == quality(rc))
            b_hit = (bc is not None and bc.root == rc.root and quality(bc) == quality(rc))
            if a_hit == b_hit:
                continue
            b_idx = slot // 2
            te, te2 = tiers_e[b_idx], tiers_e2[b_idx]
            sc = src_chords[slot]
            col = sa._color_tone(sc) if sc is not None else None
            g_root = (40 + (sc.root - 40) % 12) if sc is not None else None
            cap64_hit = (g_root is not None and col is not None and (g_root + 12 + col) > 64)

            # Check whether rhythm track in A vs B actually contains the 3rd pitch class
            a_rhy_pcs = {(p - rc.root) % 12 for k, ns in a_info["parts"].items() if k[1] != 9 and not 32 <= k[2] <= 39 and k[3] == "rhythm" for st, p, _ in ns if slot * 8 <= st < (slot + 1) * 8}
            b_rhy_pcs = {(p - rc.root) % 12 for k, ns in b_info["parts"].items() if k[1] != 9 and not 32 <= k[2] <= 39 and k[3] == "rhythm" for st, p, _ in ns if slot * 8 <= st < (slot + 1) * 8}
            third_iv = 4 if quality(rc) == "major" else 3
            a_rhy_has_3rd = third_iv in a_rhy_pcs
            b_rhy_has_3rd = third_iv in b_rhy_pcs

            if a_hit and not b_hit:
                if te == "low" and te2 != "low":
                    reason = "multicue_tier_shifted_out_of_low"
                elif te == "low" and te2 == "low" and a_rhy_has_3rd and not b_rhy_has_3rd and cap64_hit:
                    reason = "low_tier_cap64_dropped_10th_color_tone"
                elif te == "low" and te2 == "low" and a_rhy_has_3rd and not b_rhy_has_3rd:
                    reason = "low_tier_cell_dur_or_open_dropped_10th"
                elif a_rhy_has_3rd != b_rhy_has_3rd:
                    reason = "rhythm_3rd_presence_changed_other"
                else:
                    reason = "lead_plus_backing_inference_shift_no_rhythm_3rd_change"
                mm_lost_reasons[reason] += 1
                if len(mm_slot_examples) < 25:
                    mm_slot_examples.append({
                        "group_key": gk, "artist": case["artist"], "title": case["title"],
                        "bar": b_idx + 1, "half": slot % 2 + 1, "direction": "A_hit_B_miss",
                        "ref_root": rc.root, "ref_qual": quality(rc),
                        "A_qual": quality(ac) if ac else None, "B_qual": quality(bc) if bc else None,
                        "tier_E": te, "tier_E2": te2, "cap64_hit": cap64_hit,
                        "A_rhy_has_3rd": a_rhy_has_3rd, "B_rhy_has_3rd": b_rhy_has_3rd,
                        "reason": reason,
                    })
            else:
                if te != "low" and te2 == "low":
                    reason = "multicue_tier_shifted_into_low"
                elif b_rhy_has_3rd and not a_rhy_has_3rd:
                    reason = "B_added_rhythm_3rd"
                else:
                    reason = "lead_plus_backing_inference_shift_other"
                mm_gained_reasons[reason] += 1

        # --- (2) Bar activity correlation role decomposition ---
        ref_tot = np.array(ref_info["total_per_bar"], dtype=float)
        a_tot = np.array(a_info["total_per_bar"], dtype=float)
        b_tot = np.array(b_info["total_per_bar"], dtype=float)
        act_std_stats["ref"].append(float(ref_tot.std()))
        act_std_stats["A"].append(float(a_tot.std()))
        act_std_stats["B"].append(float(b_tot.std()))
        for cond_name, info in (("A", a_info), ("B", b_info)):
            for role in ("drums", "bass", "harmony"):
                arr = np.array(info["per_bar_by_role"][role], dtype=float)
                if ref_tot.std() > 0 and arr.std() > 0:
                    act_role_corrs[cond_name][role].append(float(np.corrcoef(ref_tot, arr)[0, 1]))
        ca_val = case["conditions"]["A_modeE"]["bar_activity_correlation"]
        cb_val = case["conditions"]["B_modeE2"]["bar_activity_correlation"]
        if ca_val is not None and cb_val is not None:
            act_song_breakdown.append({
                "group_key": gk, "artist": case["artist"], "title": case["title"],
                "A_corr": round(ca_val, 4), "B_corr": round(cb_val, 4), "delta": round(cb_val - ca_val, 4),
                "tiers_E": tiers_e, "tiers_E2": tiers_e2, "n_tier_diffs": n_bar_tier_diffs,
                "used_multicue": mc_info.get("used_multicue", False),
                "ref_bar_act": ref_info["total_per_bar"],
                "A_bar_act": a_info["total_per_bar"],
                "B_bar_act": b_info["total_per_bar"],
            })

        # --- (3) Accent F1 role & mechanism decomposition ---
        for role in ("drums", "bass", "harmony"):
            r_acc = ref_info["accents_by_role"][role]
            a_acc = a_info["accents_by_role"][role]
            b_acc = b_info["accents_by_role"][role]
            b_att = b_info["attacks_by_role"][role]
            a_att = a_info["attacks_by_role"][role]
            st = accent_role_stats[role]
            st["A_tp"] += len(r_acc & a_acc)
            st["A_fp"] += len(a_acc - r_acc)
            st["A_fn"] += len(r_acc - a_acc)
            st["B_tp"] += len(r_acc & b_acc)
            st["B_fp"] += len(b_acc - r_acc)
            st["B_fn"] += len(r_acc - b_acc)
            # Accents hit by A and lost by B
            for step in (r_acc & a_acc) - b_acc:
                if step in b_att:
                    st["lost_attack_present_below_median"] += 1
                else:
                    st["lost_attack_absent_in_B"] += 1
            # Accents missed by A and gained by B
            for step in (r_acc & b_acc) - a_acc:
                if step in a_att:
                    st["gained_attack_present_crossed_median"] += 1
                else:
                    st["gained_attack_new_in_B"] += 1

    # Compute micro-F1 per role for A and B
    accent_role_summary = {}
    for role, st in accent_role_stats.items():
        a_f1 = 2 * st["A_tp"] / (2 * st["A_tp"] + st["A_fp"] + st["A_fn"]) if (2 * st["A_tp"] + st["A_fp"] + st["A_fn"]) else None
        b_f1 = 2 * st["B_tp"] / (2 * st["B_tp"] + st["B_fp"] + st["B_fn"]) if (2 * st["B_tp"] + st["B_fp"] + st["B_fn"]) else None
        accent_role_summary[role] = {
            **st,
            "A_micro_f1": round(a_f1, 4) if a_f1 is not None else None,
            "B_micro_f1": round(b_f1, 4) if b_f1 is not None else None,
            "delta_micro_f1": round(b_f1 - a_f1, 4) if (a_f1 is not None and b_f1 is not None) else None,
        }

    act_song_breakdown.sort(key=lambda x: x["delta"])
    tier_same_deltas = [x["delta"] for x in act_song_breakdown if x["n_tier_diffs"] == 0]
    tier_diff_deltas = [x["delta"] for x in act_song_breakdown if x["n_tier_diffs"] > 0]

    return {
        "n_pairs": len(v2_paired["cases"]),
        "chord_reference_uncertainty_note": (
            "All 48 groups use reference_midi_inference (not human-annotated chords). "
            "On metal power-chord covers (0, 7, 12), source_harmony cannot infer major/minor unless a 3rd/10th "
            "appears in rhythm guitar or lead; thus any rule that alters 10th color-tone voicing or low-tier assignment "
            "strongly swings root_and_major_minor_accuracy even while root_accuracy stays ~0.85."
        ),
        "major_minor_regression_attribution": {
            "slots_lost_A_hit_B_miss_by_reason": dict(mm_lost_reasons),
            "slots_gained_B_hit_A_miss_by_reason": dict(mm_gained_reasons),
            "sample_lost_slots": mm_slot_examples[:15],
        },
        "bar_activity_correlation_attribution": {
            "songs_with_tier_change_E_vs_E2": tier_diff_songs,
            "total_bars_with_tier_change_out_of_384": tier_diff_bars_total,
            "mean_delta_when_tiers_identical": round(float(np.mean(tier_same_deltas)), 4) if tier_same_deltas else None,
            "n_songs_tiers_identical": len(tier_same_deltas),
            "mean_delta_when_tiers_changed": round(float(np.mean(tier_diff_deltas)), 4) if tier_diff_deltas else None,
            "n_songs_tiers_changed": len(tier_diff_deltas),
            "role_mean_corr_with_ref_total": {
                role: {
                    "A_mean": round(float(np.mean(act_role_corrs["A"][role])), 4) if act_role_corrs["A"][role] else None,
                    "A_n": len(act_role_corrs["A"][role]),
                    "B_mean": round(float(np.mean(act_role_corrs["B"][role])), 4) if act_role_corrs["B"][role] else None,
                    "B_n": len(act_role_corrs["B"][role]),
                }
                for role in ("drums", "bass", "harmony")
            },
            "mean_bar_activity_std": {k: round(float(np.mean(v)), 3) for k, v in act_std_stats.items()},
            "worst_5_activity_drops": act_song_breakdown[:5],
            "best_5_activity_gains": act_song_breakdown[-5:][::-1],
        },
        "accent_f1_attribution": accent_role_summary,
    }


def build_ablated_e(
    a_notes, chords, levels, flat, lead_bars, win_lead, style, bars, counts, window_parts, lead_key,
    *,
    use_multicue_sectioning: bool = False,
    use_fixed_6cells: bool = False,
    use_lead_thinning_and_e2_endings: bool = False,
    use_cap64: bool = False,
):
    """Single-factor ablation harness (Mode E baseline + isolated E2 factors) for motif_dev causal testing ONLY."""
    counts_arr = np.asarray(counts, dtype=float)
    if use_multicue_sectioning:
        eff_levels, mc_info = cv2.compute_multicue_section_energy(
            counts_arr, levels, win_lead, chords, bars,
            window_parts=window_parts, lead_key=lead_key, full_song=False,
        )
        blocks, tiers, entry_bars = cv2.segment_sections_v2(
            eff_levels, counts_arr, flat, bars, full_song=False,
            narrow_band_source=bool(mc_info.get("narrow_band_source", False)),
        )
    else:
        eff_levels = np.asarray(levels, dtype=float)
        blocks, tiers, entry_bars = cb.segment_musical_sections(
            eff_levels, counts_arr, flat, bars, full_song=False,
        )

    entry_set = set(entry_bars)
    pre_entry_bars = {e - 1: e for e in entry_bars if e - 1 >= 0 and tiers[e - 1] != "silent"}
    planner_g_by_slot = defaultdict(list)
    for n in sa._role(a_notes, "rhythm"):
        planner_g_by_slot[n.step // sa.SLOT].append(n)
    lead_slot_count = np.zeros(bars * 2, dtype=int)
    for pos, _, _ in win_lead:
        if 0 <= pos // sa.SLOT < bars * 2:
            lead_slot_count[pos // sa.SLOT] += 1

    out_notes = [cb.ArticulatedNote(n.role, n.step, n.pitch, n.dur, n.vel, "normal", 1.0, 0)
                 for n in a_notes if n.role == "lead"]
    active_bars = [i for i in range(bars) if tiers[i] != "silent"]
    last_active_bar = active_bars[-1] if active_bars else (bars - 1)

    for blk in blocks:
        if blk.tier == "silent":
            continue
        if use_fixed_6cells:
            cid = cv2._choose_section_cell_rule(blk, a_notes, win_lead)
            cell_a, cell_b = cv2.RIFF_CELLS[cid]["bar_a"], cv2.RIFF_CELLS[cid]["bar_b"]
        else:
            cell_a, cell_b = cb._extract_2bar_riff_cell(blk, a_notes, win_lead)
        pref_end = "pickup_push" if blk.tier == "high" else ("chord_answer" if blk.tier == "mid" else "hold_sustain")

        for b in range(blk.start_bar, blk.end_bar):
            bar_lo = b * sa.BAR
            rel = b - blk.start_bar
            is_phrase_end = (rel % 4 == 3) or (b == blk.end_bar - 1)
            is_pre_entry = b in pre_entry_bars
            is_final_bar = (b == last_active_bar) and (b == bars - 1)
            lvl = float(eff_levels[b])
            lead_on = bool(lead_bars[b])
            lead_tail_busy = int(lead_slot_count[2 * b + 1]) >= 2
            lead_tail_gap = int(lead_slot_count[2 * b + 1]) == 0
            r0, tones0, b_pc0 = cb._chord_for_slot(chords, planner_g_by_slot, 2 * b)
            r1, tones1, b_pc1 = cb._chord_for_slot(chords, planner_g_by_slot, 2 * b + 1)
            mid_bar_cc = (r0, tones0) != (r1, tones1)

            cell_map = dict(cell_a if rel % 2 == 0 else cell_b)
            ending_applied = None
            if is_final_bar:
                cell_map = {0: "sustain"}
            else:
                if mid_bar_cc and cell_map.get(8) not in ("open", "sustain"):
                    cell_map[8] = "open"
                if use_lead_thinning_and_e2_endings and lead_tail_busy and blk.tier in ("low", "mid") and not is_pre_entry:
                    for p in [k for k in list(cell_map) if k in (10, 14) and cell_map[k] == "mute"]:
                        del cell_map[p]
                    if 8 in cell_map:
                        cell_map[8] = "sustain"
                if is_pre_entry:
                    for p in [k for k in list(cell_map) if k >= 12]:
                        del cell_map[p]
                    cell_map[12] = "open"
                    cell_map[14] = "open"
                elif is_phrase_end and blk.tier in ("mid", "high"):
                    if use_lead_thinning_and_e2_endings:
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        if pref_end == "hold_sustain" or lead_tail_busy:
                            cell_map[8] = "sustain"
                            ending_applied = "hold_sustain"
                        elif pref_end == "chord_answer" and lead_tail_gap:
                            cell_map[8], cell_map[10], cell_map[12] = "open", "open", "sustain"
                            ending_applied = "chord_answer"
                        else:
                            cell_map[8], cell_map[12] = "sustain", "open"
                            if b + 1 < bars and cb._chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))[0] != r1:
                                cell_map[14] = "mute"
                    else:
                        for p in [k for k in list(cell_map) if k >= 8]:
                            del cell_map[p]
                        cell_map[8], cell_map[12] = "sustain", "open"
                        if b + 1 < bars and cb._chord_for_slot(chords, planner_g_by_slot, 2 * (b + 1))[0] != r1:
                            cell_map[14] = "mute"

            bar_attacks = sorted(cell_map.items())
            base_vel = (int(round(66 + 30 * lvl)) - (7 if lead_on and blk.tier != "high" else 0)) if use_lead_thinning_and_e2_endings else (int(round(68 + 30 * lvl)) - (5 if lead_on and blk.tier != "high" else 0))
            open_acc = []
            for idx_a, (pos, kind) in enumerate(bar_attacks):
                step = bar_lo + pos
                nxt_pos = bar_attacks[idx_a + 1][0] if idx_a + 1 < len(bar_attacks) else sa.BAR
                if pos < 8 < nxt_pos and mid_bar_cc:
                    nxt_pos = 8
                span = max(1, nxt_pos - pos)
                root_pc, tones, _ = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                g_root = 40 + (root_pc - 40) % 12
                beat_bonus = 9 if pos == 0 else 6 if pos == 8 else 4 if pos in (6, 12) else 0
                if kind == "mute":
                    dur = min(2, span)
                    gate = 0.62 if dur == 2 else 0.78
                    vel = int(np.clip(base_vel - 8 + (3 if pos % 4 == 0 else 0), 48, 96))
                    out_notes.append(cb.ArticulatedNote("rhythm", step, g_root, dur, vel, "mute", gate, 0))
                    if 7 in tones:
                        out_notes.append(cb.ArticulatedNote("rhythm", step, g_root + 7, dur, max(42, vel - 12), "mute", gate, 2))
                else:
                    open_acc.append(pos)
                    dur = (12 if is_final_bar else span) if kind == "sustain" else min(span, 6 if blk.tier == "low" else 4)
                    vel_pen = (4 if use_lead_thinning_and_e2_endings and lead_tail_busy and pos >= 8 else 0)
                    vel = int(np.clip(base_vel + beat_bonus + (6 if kind == "sustain" else 4) - vel_pen, 54, 116))
                    voicing = (0, 7, 12) if 7 in tones else (*tones[:2], 12)
                    col = sa._color_tone(chords[step // sa.SLOT]) if chords[step // sa.SLOT] is not None else None
                    if blk.tier == "low" and kind == "sustain" and col is not None and dur >= 6:
                        if (not use_cap64) or (g_root + 12 + col <= 64):
                            voicing = (0, 7, 12, 12 + col)
                    for s_idx, iv in enumerate(voicing):
                        out_notes.append(cb.ArticulatedNote("rhythm", step, g_root + iv, dur, max(46, vel - 3 * s_idx), kind, 0.96, 5 * s_idx))

            bass_pos = sorted(set(open_acc) | {0} | ({8} if mid_bar_cc else set()))
            if blk.tier == "high" and not is_final_bar:
                for anc in (4, 12):
                    if anc in cell_map and anc not in bass_pos and len(bass_pos) < 5:
                        bass_pos.append(anc)
                bass_pos.sort()
            for idx_b, pos in enumerate(bass_pos):
                step = bar_lo + pos
                nxt_pos = bass_pos[idx_b + 1] if idx_b + 1 < len(bass_pos) else sa.BAR
                if pos < 8 < nxt_pos and mid_bar_cc:
                    nxt_pos = 8
                dur = 12 if (is_final_bar and pos == 0) else max(1, nxt_pos - pos)
                root_pc, _, bass_pc = (r0, tones0, b_pc0) if pos < 8 else (r1, tones1, b_pc1)
                use_pc = bass_pc if pos in (0, 8) else root_pc
                b_pitch = 28 + (use_pc - 28) % 12
                is_p = pos in open_acc
                b_vel = int(np.clip(base_vel + (8 if pos == 0 else 5 if pos == 8 else 3 if is_p else -5), 54, 114))
                out_notes.append(cb.ArticulatedNote("bass", step, b_pitch, dur, b_vel, "open" if is_p else "mute", 0.92, 0))

            if is_final_bar:
                out_notes.append(cb.ArticulatedNote("drums", bar_lo, sa.KICK, 0, 112, "open", 1.0, 0))
                out_notes.append(cb.ArticulatedNote("drums", bar_lo, sa.CRASH, 0, 114, "open", 1.0, 0))
                continue
            snare_pos = {4, 12}
            kick_pos = {0} | {p for p in open_acc if p not in snare_pos}
            if blk.tier == "low":
                kick_pos = {p for p in kick_pos if p in (0, 8)} or {0}
            elif blk.tier == "mid" and len(kick_pos) > 3:
                kick_pos = set(sorted(kick_pos)[:3])
            elif blk.tier == "high":
                if 8 not in kick_pos and 6 not in kick_pos:
                    kick_pos.add(8)
                if len(kick_pos) <= 2 and 10 in cell_map:
                    kick_pos.add(10)
            fill_start = 16
            if is_pre_entry:
                fill_start = 8 if (tiers[pre_entry_bars[b]] == "high" and blk.tier in ("low", "mid")) else 12
            has_crash = (b in entry_set) or (b == active_bars[0])
            if has_crash:
                out_notes.append(cb.ArticulatedNote("drums", bar_lo, sa.CRASH, 0, 112, "open", 1.0, 0))
            cym_cls, cym_steps = (sa.HAT, [0, 4, 8, 12]) if blk.tier == "low" else ((sa.HAT, [0, 2, 4, 6, 8, 10, 12, 14]) if blk.tier == "mid" else (cb.OPEN_HAT, [0, 4, 8, 12]))
            for pos in cym_steps:
                if pos >= fill_start or (pos == 0 and has_crash):
                    continue
                out_notes.append(cb.ArticulatedNote("drums", bar_lo + pos, cym_cls, 0, int(np.clip(base_vel - 2 + (6 if pos % 4 == 0 else -7), 44, 104)), "normal", 1.0, 0))
            for pos in sorted(kick_pos):
                if pos < fill_start:
                    out_notes.append(cb.ArticulatedNote("drums", bar_lo + pos, sa.KICK, 0, int(np.clip(base_vel + 10 + (6 if pos == 0 else 2), 68, 118)), "open", 1.0, 0))
            for pos in sorted(snare_pos):
                if pos < fill_start:
                    out_notes.append(cb.ArticulatedNote("drums", bar_lo + pos, sa.SNARE, 0, int(np.clip(base_vel + (6 if blk.tier == "low" else 14), 64, 120)), "open", 1.0, 0))
            if fill_start < 16:
                pat = [(8, sa.KICK, 106), (8, sa.SNARE, 104), (10, sa.SNARE, 100), (12, sa.TOM_HIGH, 106), (13, sa.TOM_HIGH, 98), (14, sa.TOM_MID, 108), (15, sa.TOM_LOW, 112)] if fill_start == 8 else [(12, sa.SNARE, 106), (14, sa.TOM_MID, 108), (15, sa.TOM_LOW, 112)]
                for pos, dc, fv in pat:
                    out_notes.append(cb.ArticulatedNote("drums", bar_lo + pos, dc, 0, fv, "open", 1.0, 0))
    return out_notes


def run_motif_dev_single_factor_ablations() -> dict:
    """Test isolated E2 factors on 9 independent 8-bar windows from motif_dev (3 songs x 3 windows)."""
    planner = band_cover.load_planner(CLEAN_CKPT)
    abl_dir = OUT / "stage3_motif_dev_ablation_midis"
    abl_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        ("E_baseline", dict()),
        ("E_plus_multicue_sectioning", dict(use_multicue_sectioning=True)),
        ("E_plus_fixed_6cells", dict(use_fixed_6cells=True)),
        ("E_plus_lead_thin_and_endings", dict(use_lead_thinning_and_e2_endings=True)),
        ("E_plus_cap64", dict(use_cap64=True)),
        ("E2_full", None),
    ]

    windows_spec = [
        (MOTIF_DEV_SONGS[0], 1), (MOTIF_DEV_SONGS[0], 9), (MOTIF_DEV_SONGS[0], 17),
        (MOTIF_DEV_SONGS[1], 1), (MOTIF_DEV_SONGS[1], 9), (MOTIF_DEV_SONGS[1], 17),
        (MOTIF_DEV_SONGS[2], 1), (MOTIF_DEV_SONGS[2], 9), (MOTIF_DEV_SONGS[2], 17),
    ]
    programs = {**PROGRAMS, "rhythm": 30, "guitar_feature": 30}
    per_variant = {name: defaultdict(list) for name, _ in variants}
    window_rows = []

    for song, sb in windows_spec:
        src_path = song["path"]
        raw = src_path.read_bytes()
        parts, ok = read_parts_for_window(raw, sb, 8)
        if not parts:
            continue
        lead_key, _ = band_cover.select_lead_key_for_window(parts, None, sb, 8)
        all_lead = monophonic(parts[lead_key])
        s0 = (sb - 1) * 16
        win_lead = [(p - s0, pt, min(d, s0 + 128 - p)) for p, pt, d in all_lead if s0 <= p < s0 + 128]
        if not win_lead:
            continue
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))

        harmony, groove = band_cover.plan(planner, win_lead, 8, "metal")
        role_events = band_cover.arrange(win_lead, harmony, groove, "metal", thresholds=planner.groove_thresholds)
        a_notes = sa.to_notes(role_events)
        window_parts = sa.slice_parts(parts, sb - 1, 8)
        chords = source_harmony(None, window_parts, lead_key, 16, use_markers=False)
        counts = sa.bar_activity(window_parts, lead_key, 8)
        levels, flat = sa.activity_levels(counts, full_song=False)
        lead_bars = sa.lead_activity(win_lead, 8)

        wdir = abl_dir / f"{song['tag']}_b{sb}_{sb+7}"
        wdir.mkdir(parents=True, exist_ok=True)
        ref_mid = wdir / "ref.mid"
        g_tracks, _ = restore_reference(src_path, ref_mid, sb, 8)

        wrec = {"song": song["tag"], "start_bar": sb, "variants": {}}
        for vname, kw in variants:
            out_mid = wdir / f"{vname}.mid"
            if kw is None:
                chosen, _ = cv2.build_cohesive_mode_e2(
                    a_notes, chords, levels, flat, lead_bars, win_lead, "metal", 8,
                    full_song=False, counts=counts, window_parts=window_parts, lead_key=lead_key,
                )
            else:
                chosen = build_ablated_e(a_notes, chords, levels, flat, lead_bars, win_lead, "metal", 8, counts, window_parts, lead_key, **kw)
            cb.write_articulated_notes_midi(out_mid, chosen, tempo, bars=8, programs=programs)
            sa.preserve_source_lead_and_tempo(out_mid, src_mid, lead_key, sb, 8)
            case = {
                "id": f"{song['tag']}_b{sb}_{vname}",
                "bars": 8,
                "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": g_tracks},
                "rule_based": generated_spec(out_mid),
                "learned": generated_spec(out_mid),
            }
            sc = score_case(wdir, case)["conditions"]["rule_based"]
            wrec["variants"][vname] = {m: (round(g(sc), 4) if g(sc) is not None else None) for m, g in METRICS.items()}
            for m, g in METRICS.items():
                if g(sc) is not None:
                    per_variant[vname][m].append(float(g(sc)))
        window_rows.append(wrec)

    summary = {}
    base_means = {m: (float(np.mean(per_variant["E_baseline"][m])) if per_variant["E_baseline"][m] else None) for m in METRICS}
    for vname, _ in variants:
        summary[vname] = {}
        for m in METRICS:
            vals = per_variant[vname][m]
            mean = float(np.mean(vals)) if vals else None
            delta = (mean - base_means[m]) if (mean is not None and base_means[m] is not None) else None
            summary[vname][m] = {
                "n": len(vals),
                "mean": round(mean, 4) if mean is not None else None,
                "delta_vs_E_baseline": round(delta, 4) if delta is not None else None,
            }
    return {"n_motif_dev_windows": len(window_rows), "summary_by_variant": summary, "windows": window_rows}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    part_a = diagnose_48_existing_pairs()
    part_b = run_motif_dev_single_factor_ablations()
    full = {"part_a_48_pairs_observational": part_a, "part_b_motif_dev_causal_ablations": part_b}
    (OUT / "stage3_e2_regression_diagnosis.json").write_text(json.dumps(full, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== PART A: 48-PAIR OBSERVATIONAL ATTRIBUTION ===")
    print("Major/Minor lost slots:", part_a["major_minor_regression_attribution"]["slots_lost_A_hit_B_miss_by_reason"])
    print("Major/Minor gained slots:", part_a["major_minor_regression_attribution"]["slots_gained_B_hit_A_miss_by_reason"])
    print("Activity corr:", json.dumps({k: v for k, v in part_a["bar_activity_correlation_attribution"].items() if not k.endswith("_5_activity_drops") and not k.endswith("_5_activity_gains")}, indent=2))
    print("Accent F1 by role:", json.dumps(part_a["accent_f1_attribution"], indent=2))
    print("\n=== PART B: MOTIF_DEV SINGLE-FACTOR CAUSAL ABLATIONS ===")
    for vname, mdict in part_b["summary_by_variant"].items():
        line = " | ".join(f"{m[:10]}={d['mean']} (Δ{d['delta_vs_E_baseline']:+.4f})" for m, d in mdict.items() if d["mean"] is not None)
        print(f"  {vname:30s}: {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
