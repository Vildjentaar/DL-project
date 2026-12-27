"""Integration Evaluation v3 — Stage 1 & Stage 2:
Stage 1: Validate Solo setting on Mode E:
  A = Mode E + phrased
  C = Mode E + melodic_v2
  - Full-song pure-4/4 songs (all 28 shared 4-bar solo slots incl. fixed Stone Sour — Choose,
    PLUS all pure-4/4 songs with NO 4-bar solo slot to verify short_2bar_answer / skip behavior).
  - Exact per-role (lead, bass, rhythm, drums) event-level diff between A and C, explicitly counting
    any band-reentry pickup/fill or solo-tier accompaniment changes.
  - Symbolic cleanliness (overlaps, dangling notes, pitchwheel=0 reset, lead/tempo match, clearance).
  - Separate Stone Sour — Choose post-fix report (A, C, B).
Stage 2: Short-window (8-bar, no solo) integration regression check on all 48 v2-evaluated groups:
  - Verify Mode E + melodic_v2 (C) matches Mode E + phrased (A) at both note-event level and score level.
Purely symbolic (ZERO WAV/MP3 rendering, ZERO new training).
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

from prepare_screened_bundle import generated_spec, restore_reference
from run_integration_eval_v1 import (
    CLEAN_CKPT,
    EXPECTED_CLEAN_SHA,
    H,
    METRICS,
    PARTITIONS,
    PKG,
    PREV_SCORES,
    check_stage4_protocol_and_calibration,
    git_info,
    sha256_file,
    summarize_paired,
)
from run_v3_symbolic_evaluation import detailed_solo_metrics, symbolic_midi_check
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover import cohesive_v2 as cv2
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts, read_parts_for_window

V2_OUT = H / "outputs/arrangement_integration_eval_v2"
OUT = H / "outputs/arrangement_integration_eval_v3"
MID_SOLO_DIR = OUT / "full_song_modeE_A_vs_C_midis"
MID_WIN_DIR = OUT / "screened_48_8bar_C_midis"

STONE_SOUR_GK = "single:gigamidi:58290cedb318f7052ff239615cc5f695"


def extract_role_note_events(mid_path: Path) -> dict[str, list[tuple[int, int, int, int]]]:
    """Return {track_name: sorted list of (onset_tick, dur_tick, pitch, velocity)}."""
    mid = MidiFile(mid_path)
    out: dict[str, list[tuple[int, int, int, int]]] = {}
    for tr in mid.tracks[1:]:
        name = tr.name or ""
        tick = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        evs: list[tuple[int, int, int, int]] = []
        for m in tr:
            tick += m.time
            if m.type == "note_on" and m.velocity > 0:
                active[(m.channel, m.note)].append((tick, m.velocity))
            elif m.type == "note_off" or (m.type == "note_on" and m.velocity == 0):
                st = active.get((m.channel, m.note))
                if st:
                    t0, vel = st.pop(0)
                    evs.append((t0, tick - t0, m.note, vel))
        evs.sort()
        out[name] = evs
    return out


def diff_accompaniment_roles(mid_a: Path, mid_c: Path, solo_win_a, solo_win_c) -> dict:
    """Compare lead, bass, rhythm, drums event-by-event between A and C."""
    ea = extract_role_note_events(mid_a)
    ec = extract_role_note_events(mid_c)
    tpb = MidiFile(mid_a).ticks_per_beat
    bar_ticks = 4 * tpb
    # Determine bars in or immediately adjacent to any solo window
    solo_bars_set: set[int] = set()
    for sw in (solo_win_a, solo_win_c):
        if sw is not None:
            for b in range(sw[0], sw[1] + 1):  # include reentry bar sw[1]
                solo_bars_set.add(b)

    role_diffs = {}
    total_non_solo_diffs = 0
    reentry_pickup_or_fill_bars = set()
    inside_solo_window_diff_bars = set()
    outside_solo_diff_bars = set()

    for role in ("lead", "bass", "rhythm", "drums"):
        la = ea.get(role, [])
        lc = ec.get(role, [])
        if la == lc:
            role_diffs[role] = {"exact_match": True, "n_A": len(la), "n_C": len(lc), "n_only_A": 0, "n_only_C": 0, "diff_bars_one_based": []}
            continue
        ca = Counter(la)
        cc = Counter(lc)
        only_a = list((ca - cc).elements())
        only_c = list((cc - ca).elements())
        diff_bars = sorted({ev[0] // bar_ticks + 1 for ev in only_a + only_c})
        role_diffs[role] = {
            "exact_match": False,
            "n_A": len(la),
            "n_C": len(lc),
            "n_only_A": len(only_a),
            "n_only_C": len(only_c),
            "diff_bars_one_based": diff_bars,
        }
        total_non_solo_diffs += len(only_a) + len(only_c)
        for b1 in diff_bars:
            if solo_win_c and b1 == solo_win_c[1] - 1:
                reentry_pickup_or_fill_bars.add(b1)
            if b1 in solo_bars_set:
                inside_solo_window_diff_bars.add(b1)
            else:
                outside_solo_diff_bars.add(b1)

    return {
        "all_four_roles_exact_match": total_non_solo_diffs == 0,
        "total_accompaniment_event_diffs": total_non_solo_diffs,
        "roles": role_diffs,
        "reentry_pickup_or_fill_diff_bars": sorted(reentry_pickup_or_fill_bars),
        "inside_solo_or_reentry_diff_bars": sorted(inside_solo_window_diff_bars),
        "outside_solo_diff_bars": sorted(outside_solo_diff_bars),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    MID_SOLO_DIR.mkdir(parents=True, exist_ok=True)
    MID_WIN_DIR.mkdir(parents=True, exist_ok=True)

    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean checkpoint SHA mismatch: {clean_sha}"

    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = {r["group_key_v2"]: r for r in csv.DictReader(f)}
    with (V2_OUT / "coverage_comparison_v1_vs_v2.csv").open(encoding="utf-8-sig", newline="") as f:
        v2_cov = list(csv.DictReader(f))
    v2_paired = json.loads((V2_OUT / "paired_scores_A_vs_B_v2.json").read_text(encoding="utf-8"))
    v2_cases_by_id = {c["id"]: c for c in v2_paired["cases"]}
    prev_scores = json.loads(PREV_SCORES.read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    eval_48_ids = [r["group_key"] for r in v2_cov if r["v2_status"] == "evaluated"]
    assert len(eval_48_ids) == 48, f"Expected 48 evaluated v2 groups, got {len(eval_48_ids)}"

    planner = band_cover.load_planner(CLEAN_CKPT)
    t0 = time.perf_counter()

    # =========================================================================
    # STAGE 1: Full-song Mode E + phrased (A) vs Mode E + melodic_v2 (C)
    # =========================================================================
    solo_rows = []
    stone_sour_report = None

    for gk in eval_48_ids:
        mrow = manifest[gk]
        src_path = PKG / mrow["midi_file"]
        raw = src_path.read_bytes()
        full_parts = read_parts(raw)
        if not full_parts:
            # Song has a non-4/4 meter change outside its 8-bar window -> skip full-song 4/4 solo
            continue

        safe = gk.replace(":", "_")
        lead_key = band_cover.select_lead_key(full_parts, None)
        all_lead = monophonic(full_parts[lead_key])
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))
        total_bars = ceil(max(pos + d for ns in full_parts.values() for pos, _, d in ns) / 16)
        full_counts = sa.bar_activity(full_parts, lead_key, total_bars)
        win_4bar = sa.find_solo_window(all_lead, full_counts, total_bars, solo_bars=4)
        win_2bar = None if win_4bar is not None else cv2.find_short_guitar_answer_window(all_lead, full_counts, total_bars, answer_bars=2)

        fdir = MID_SOLO_DIR / safe
        fdir.mkdir(parents=True, exist_ok=True)
        mid_a = fdir / "A_modeE_phrased_full.mid"
        mid_c = fdir / "C_modeE_melodic_v2_full.mid"

        meta_a = band_cover.write_source_aware_cover(
            mid_a, planner, src_mid, full_parts, lead_key, all_lead, total_bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="phrased", preserve_source_lead=True,
        )
        meta_c = band_cover.write_source_aware_cover(
            mid_c, planner, src_mid, full_parts, lead_key, all_lead, total_bars, tempo, "metal",
            mode="E", start_bar=1, use_markers=False, full_song=True,
            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
        )

        sym_a = symbolic_midi_check(mid_a, src_path, lead_key, 1, total_bars)
        sym_c = symbolic_midi_check(mid_c, src_path, lead_key, 1, total_bars)
        sw_a = tuple(meta_a["solo_window_one_based"]) if meta_a["solo_window_one_based"] else None
        sw_c = tuple(meta_c["solo_window_one_based"]) if meta_c["solo_window_one_based"] else None

        sm_a = detailed_solo_metrics(mid_a, sw_a, all_lead) if sw_a is not None else None
        sm_c = detailed_solo_metrics(mid_c, sw_c, all_lead) if sw_c is not None else None
        acc_diff = diff_accompaniment_roles(mid_a, mid_c, sw_a, sw_c)

        if win_4bar is not None:
            slot_category = "shared_4bar_solo"
        elif win_2bar is not None:
            slot_category = "no_4bar_slot_C_short_2bar_answer"
        else:
            slot_category = "no_solo_slot_both_skipped"

        def is_clean(sym, sm):
            return bool(
                sym["lead_exact_match"]
                and sym["tempo_map_exact_match"]
                and sym["dangling_unclosed_notes"] == 0
                and sym["same_pitch_overlaps_non_lead"] == 0
                and not sym["solo_lead_overlap_bars"]
                and (sm is None or sm.get("pitchwheel_ends_at_zero", True))
            )

        rec = {
            "group_key": gk,
            "partition": mrow["partition"],
            "artist": mrow["artist"],
            "title": mrow["title"],
            "total_bars": total_bars,
            "slot_category": slot_category,
            "A_solo_window": list(sw_a) if sw_a else None,
            "C_solo_window": list(sw_c) if sw_c else None,
            "A_solo_notes": meta_a["solo_notes"],
            "C_solo_notes": meta_c["solo_notes"],
            "A_symbolic_clean": is_clean(sym_a, sm_a),
            "C_symbolic_clean": is_clean(sym_c, sm_c),
            "A_symbolic_checks": sym_a,
            "C_symbolic_checks": sym_c,
            "A_solo_metrics": sm_a,
            "C_solo_metrics": sm_c,
            "accompaniment_diff": acc_diff,
            "A_edits_solo_exit_pickups": meta_a["edits"].get("solo_exit_pickups", 0),
            "C_edits_solo_exit_pickups": meta_c["edits"].get("solo_exit_pickups", 0),
            "A_edits_transition_fills": meta_a["edits"].get("transition_fills", 0),
            "C_edits_transition_fills": meta_c["edits"].get("transition_fills", 0),
        }
        solo_rows.append(rec)

        if gk == STONE_SOUR_GK:
            # Also verify B (Mode E2 + melodic_v2) after fix for complete Stone Sour report
            mid_b = fdir / "B_modeE2_melodic_v2_full.mid"
            meta_b = band_cover.write_source_aware_cover(
                mid_b, planner, src_mid, full_parts, lead_key, all_lead, total_bars, tempo, "metal",
                mode="E2", start_bar=1, use_markers=False, full_song=True,
                add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
            )
            sym_b = symbolic_midi_check(mid_b, src_path, lead_key, 1, total_bars)
            sw_b = tuple(meta_b["solo_window_one_based"]) if meta_b["solo_window_one_based"] else None
            sm_b = detailed_solo_metrics(mid_b, sw_b, all_lead) if sw_b is not None else None
            stone_sour_report = {
                "group_key": gk,
                "artist": mrow["artist"],
                "title": mrow["title"],
                "root_cause": (
                    "In src/songgen/cover/cohesive_v2.py::build_melodic_solo_v2, bar 3 called "
                    "snap(..., lo=64, hi=resolved-4, chord_only=True). When resolved==72, [64, 68] is a "
                    "5-semitone window where the Bar 3 chord had neither core tones nor root, so "
                    "core_chord_tones() returned [] and min(pool) raised ValueError."
                ),
                "fix_applied": (
                    "Extended core_chord_tones() fallback ONLY when both core tones and root are empty "
                    "inside [lo, hi] to widen cleanly to [min(lo, 60), max(hi, 79)] — zero change to any "
                    "previously succeeding song."
                ),
                "A_modeE_phrased": {"symbolic_clean": is_clean(sym_a, sm_a), "solo_metrics": sm_a, "midi": str(mid_a)},
                "C_modeE_melodic_v2": {"symbolic_clean": is_clean(sym_c, sm_c), "solo_metrics": sm_c, "midi": str(mid_c)},
                "B_modeE2_melodic_v2": {"symbolic_clean": is_clean(sym_b, sm_b), "solo_metrics": sm_b, "midi": str(mid_b)},
                "A_vs_C_accompaniment_diff": acc_diff,
            }

    # Summarize Stage 1
    cat_counts = dict(Counter(r["slot_category"] for r in solo_rows))
    shared4 = [r for r in solo_rows if r["slot_category"] == "shared_4bar_solo"]
    short2 = [r for r in solo_rows if r["slot_category"] == "no_4bar_slot_C_short_2bar_answer"]
    skipped = [r for r in solo_rows if r["slot_category"] == "no_solo_slot_both_skipped"]

    def mean_solo(rows, side, key):
        vals = [r[side][key] for r in rows if r[side] is not None and r[side].get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    stage1_summary = {
        "pure_4_4_full_songs_tested": len(solo_rows),
        "slot_category_counts": cat_counts,
        "shared_4bar_solo": {
            "n_songs": len(shared4),
            "A_symbolic_clean": f"{sum(r['A_symbolic_clean'] for r in shared4)}/{len(shared4)}",
            "C_symbolic_clean": f"{sum(r['C_symbolic_clean'] for r in shared4)}/{len(shared4)}",
            "all_four_accompaniment_roles_exact_match": f"{sum(r['accompaniment_diff']['all_four_roles_exact_match'] for r in shared4)}/{len(shared4)}",
            "songs_with_reentry_pickup_or_fill_diff": sum(bool(r["accompaniment_diff"]["reentry_pickup_or_fill_diff_bars"]) for r in shared4),
            "songs_with_any_other_accompaniment_diff": sum(not r["accompaniment_diff"]["all_four_roles_exact_match"] for r in shared4),
            "A_mean_note_count": mean_solo(shared4, "A_solo_metrics", "note_count"),
            "C_mean_note_count": mean_solo(shared4, "C_solo_metrics", "note_count"),
            "A_mean_rest_ratio": mean_solo(shared4, "A_solo_metrics", "rest_ratio"),
            "C_mean_rest_ratio": mean_solo(shared4, "C_solo_metrics", "rest_ratio"),
            "A_mean_clearance_beats": mean_solo(shared4, "A_solo_metrics", "clearance_before_band_reentry_beats"),
            "C_mean_clearance_beats": mean_solo(shared4, "C_solo_metrics", "clearance_before_band_reentry_beats"),
            "A_mean_pitchwheel_events": mean_solo(shared4, "A_solo_metrics", "pitchwheel_events"),
            "C_mean_pitchwheel_events": mean_solo(shared4, "C_solo_metrics", "pitchwheel_events"),
        },
        "short_2bar_answer_when_no_4bar_slot": {
            "n_songs": len(short2),
            "A_symbolic_clean": f"{sum(r['A_symbolic_clean'] for r in short2)}/{len(short2)}",
            "C_symbolic_clean": f"{sum(r['C_symbolic_clean'] for r in short2)}/{len(short2)}",
            "C_mean_note_count": mean_solo(short2, "C_solo_metrics", "note_count"),
            "C_mean_rest_ratio": mean_solo(short2, "C_solo_metrics", "rest_ratio"),
            "C_mean_clearance_beats": mean_solo(short2, "C_solo_metrics", "clearance_before_band_reentry_beats"),
            "songs_with_solo_window_accompaniment_change": sum(not r["accompaniment_diff"]["all_four_roles_exact_match"] for r in short2),
            "songs_with_reentry_pickup_or_fill_change": sum(bool(r["accompaniment_diff"]["reentry_pickup_or_fill_diff_bars"]) for r in short2),
            "songs_with_outside_solo_accompaniment_diff": sum(bool(r["accompaniment_diff"]["outside_solo_diff_bars"]) for r in short2),
            "details": [
                {
                    "group_key": r["group_key"], "artist": r["artist"], "title": r["title"],
                    "C_solo_window": r["C_solo_window"], "C_solo_notes": r["C_solo_notes"],
                    "solo_exit_pickups_A_to_C": [r["A_edits_solo_exit_pickups"], r["C_edits_solo_exit_pickups"]],
                    "transition_fills_A_to_C": [r["A_edits_transition_fills"], r["C_edits_transition_fills"]],
                    "accompaniment_diff_bars_by_role": {k: v["diff_bars_one_based"] for k, v in r["accompaniment_diff"]["roles"].items()},
                    "outside_solo_diff_bars": r["accompaniment_diff"]["outside_solo_diff_bars"],
                }
                for r in short2
            ],
        },
        "no_solo_slot_both_skipped": {
            "n_songs": len(skipped),
            "A_symbolic_clean": f"{sum(r['A_symbolic_clean'] for r in skipped)}/{len(skipped)}",
            "C_symbolic_clean": f"{sum(r['C_symbolic_clean'] for r in skipped)}/{len(skipped)}",
            "all_four_accompaniment_roles_exact_match": f"{sum(r['accompaniment_diff']['all_four_roles_exact_match'] for r in skipped)}/{len(skipped)}",
        },
    }

    # =========================================================================
    # STAGE 2: 48-group 8-bar short-window regression check (A vs C, no solo)
    # =========================================================================
    reg_rows = []
    n_note_exact = 0
    n_score_exact = 0
    for gk in eval_48_ids:
        mrow = manifest[gk]
        safe = gk.replace(":", "_")
        src_path = PKG / mrow["midi_file"]
        win = win_by_group[gk]
        start_bar, bars = int(win["start_bar"]), int(win["bars"])
        raw = src_path.read_bytes()
        parts, win_reason = read_parts_for_window(raw, start_bar, bars)
        assert parts and win_reason == "ok"
        lead_key, _ = band_cover.select_lead_key_for_window(parts, None, start_bar, bars)
        all_lead = monophonic(parts[lead_key])
        src_mid = MidiFile(src_path)
        tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))
        start_step = (start_bar - 1) * 16
        end_step = start_step + bars * 16
        win_lead = [(pos - start_step, p, min(d, end_step - pos)) for pos, p, d in all_lead if start_step <= pos < end_step]

        c_dir = MID_WIN_DIR / safe
        c_dir.mkdir(parents=True, exist_ok=True)
        mid_c = c_dir / "C_modeE_melodic_v2.mid"
        band_cover.write_source_aware_cover(
            mid_c, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
            mode="E", start_bar=start_bar, use_markers=False, full_song=False,
            add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
        )

        mid_a_v2 = V2_OUT / "screened_8bar_midis" / safe / "A_modeE.mid"
        ref_v2 = V2_OUT / "screened_8bar_midis" / safe / "reference_restored.mid"
        note_diff = diff_accompaniment_roles(mid_a_v2, mid_c, None, None)

        # Score C against exact same restored reference as v2
        guitar_tracks, _ = restore_reference(src_path, c_dir / "reference_restored_check.mid", start_bar, bars)
        case = {
            "id": gk,
            "bars": bars,
            "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(ref_v2), "lead_tracks": [], "riff_tracks": guitar_tracks},
            "rule_based": generated_spec(mid_a_v2),
            "learned": generated_spec(mid_c),
        }
        scored = score_case(OUT, case)
        c_cond = scored["conditions"]["learned"]
        a_v2_cond = v2_cases_by_id[gk]["conditions"]["A_modeE"]
        score_diffs = {}
        for m_name, getter in METRICS.items():
            va, vc = getter(a_v2_cond), getter(c_cond)
            if va is None and vc is None:
                continue
            if (va is None) != (vc is None) or abs(float(va) - float(vc)) > 1e-9:
                score_diffs[m_name] = {"A_v2": va, "C_v3": vc}
        if note_diff["all_four_roles_exact_match"]:
            n_note_exact += 1
        if not score_diffs:
            n_score_exact += 1
        reg_rows.append({
            "group_key": gk,
            "partition": mrow["partition"],
            "artist": mrow["artist"],
            "title": mrow["title"],
            "note_events_exact_match": note_diff["all_four_roles_exact_match"],
            "total_note_diffs": note_diff["total_accompaniment_event_diffs"],
            "score_exact_match": len(score_diffs) == 0,
            "score_diffs": score_diffs,
        })

    stage2_summary = {
        "n_groups_checked": len(reg_rows),
        "remaining_excluded_not_converted": 70 - len(reg_rows),
        "note_events_exact_match_count": f"{n_note_exact}/{len(reg_rows)}",
        "score_exact_match_count": f"{n_score_exact}/{len(reg_rows)}",
        "any_diff_groups": [r for r in reg_rows if not r["note_events_exact_match"] or not r["score_exact_match"]],
    }

    elapsed = round(time.perf_counter() - t0, 2)

    (OUT / "stage1_modeE_solo_A_vs_C.json").write_text(json.dumps({"elapsed_s": elapsed, "summary": stage1_summary, "songs": solo_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "stone_sour_choose_fix_report.json").write_text(json.dumps(stone_sour_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "stage2_short_window_48_regression.json").write_text(json.dumps({"summary": stage2_summary, "groups": reg_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Per-song CSV for Stage 1
    with (OUT / "stage1_modeE_solo_A_vs_C.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "group_key", "partition", "artist", "title", "total_bars", "slot_category",
            "A_solo_window", "C_solo_window", "A_solo_notes", "C_solo_notes",
            "A_clean", "C_clean", "all_4_roles_exact", "acc_event_diffs",
            "reentry_diff_bars", "outside_solo_diff_bars",
            "A_rest_ratio", "C_rest_ratio", "A_clearance_beats", "C_clearance_beats",
            "A_pitchwheel", "C_pitchwheel",
        ]
        w = csv.writer(f)
        w.writerow(cols)
        for r in solo_rows:
            sma, smc = r["A_solo_metrics"] or {}, r["C_solo_metrics"] or {}
            ad = r["accompaniment_diff"]
            w.writerow([
                r["group_key"], r["partition"], r["artist"], r["title"], r["total_bars"], r["slot_category"],
                r["A_solo_window"] or "", r["C_solo_window"] or "", r["A_solo_notes"], r["C_solo_notes"],
                r["A_symbolic_clean"], r["C_symbolic_clean"], ad["all_four_roles_exact_match"], ad["total_accompaniment_event_diffs"],
                ad["reentry_pickup_or_fill_diff_bars"], ad["outside_solo_diff_bars"],
                sma.get("rest_ratio", ""), smc.get("rest_ratio", ""),
                sma.get("clearance_before_band_reentry_beats", ""), smc.get("clearance_before_band_reentry_beats", ""),
                sma.get("pitchwheel_events", ""), smc.get("pitchwheel_events", ""),
            ])

    print(f"[Stage 1+2 Done in {elapsed}s]")
    print("[Stage 1 Summary]:", json.dumps(stage1_summary, indent=2, ensure_ascii=False))
    print("[Stone Sour Fix]:", json.dumps({k: v for k, v in stone_sour_report.items() if k != "A_vs_C_accompaniment_diff"}, indent=2, ensure_ascii=False))
    print("[Stage 2 48-Window Regression]:", json.dumps(stage2_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
