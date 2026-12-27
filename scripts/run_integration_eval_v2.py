"""Integration Evaluation v2 (Coverage Repair):
1. Keeps Version A (Mode E + phrased) and Version B (rule-based Mode E2 + melodic_v2) frozen,
   clean band_planner_clean_v2.pt ONLY (RiffCellSelector OFF, no legacy helper checkpoints).
2. Uses repaired shared input pipeline:
   - pilot_data.read_parts_for_window(raw, start_bar, bars): validates native downbeat-aligned 4/4
     inside the approved 8-bar window without forcing 3/4, 6/8, or in-window/misaligned meter changes.
   - band_cover.select_lead_key_for_window(parts, None, start_bar, bars): preserves full-song lead
     when active in window, falls back deterministically to active window melodic track otherwise.
3. Reproduces the previous 28 pairs and verifies exact parity against arrangement_integration_eval_v1.
4. Evaluates newly valid groups and reports 3 separate summaries:
   - previous_28
   - newly_added
   - combined
   plus separate full-song solo evaluation (ONLY on pure full-song 4/4 MIDIs with a shared >=4-bar slot).
5. Purely symbolic (ZERO WAV/MP3 rendering, ZERO new training, v2 final test CLOSED, 75% target open).
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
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
    P,
    PARTITIONS,
    PKG,
    PREV_SCORES,
    check_stage4_protocol_and_calibration,
    git_info,
    run_provenance_audit,
    sha256_file,
    summarize_paired,
)
from run_v3_symbolic_evaluation import detailed_solo_metrics, symbolic_midi_check
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts, read_parts_for_window

V1_OUT = H / "outputs/arrangement_integration_eval_v1"
OUT = H / "outputs/arrangement_integration_eval_v2"
MID_8_DIR = OUT / "screened_8bar_midis"
MID_FULL_DIR = OUT / "full_song_solo_midis"


def verify_prev28_reproduction(v1_cases: list[dict], v2_by_id: dict[str, dict]) -> dict:
    """Compare every metric of the previous 28 evaluated pairs between v1 and v2."""
    diffs = []
    exact_matches = 0
    for c1 in v1_cases:
        gk = c1["id"]
        c2 = v2_by_id.get(gk)
        if c2 is None:
            diffs.append({"group_key": gk, "error": "missing_in_v2"})
            continue
        group_diffs = {}
        for cond in ("A_modeE", "B_modeE2"):
            for m_name, getter in METRICS.items():
                v1 = getter(c1["conditions"][cond])
                v2 = getter(c2["conditions"][cond])
                if v1 is None and v2 is None:
                    continue
                if (v1 is None) != (v2 is None) or abs(float(v1) - float(v2)) > 1e-9:
                    group_diffs[f"{cond}.{m_name}"] = {"v1": v1, "v2": v2}
        if group_diffs:
            diffs.append({"group_key": gk, "diffs": group_diffs})
        else:
            exact_matches += 1
    return {
        "n_v1_evaluated": len(v1_cases),
        "n_exact_match_in_v2": exact_matches,
        "n_changed_or_missing": len(diffs),
        "changed_details": diffs,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    MID_8_DIR.mkdir(parents=True, exist_ok=True)
    MID_FULL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Freeze configuration
    clean_sha = sha256_file(CLEAN_CKPT)
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean checkpoint SHA mismatch: {clean_sha}"
    frozen_cfg = {
        "git": git_info(),
        "planner_checkpoint": str(CLEAN_CKPT),
        "planner_sha256": clean_sha,
        "riff_cell_selector_loaded": False,
        "character_groove_loaded": False,
        "arrangement_density_loaded": False,
        "version_A": {"mode": "E", "solo_mode": "phrased", "style": "metal", "preserve_source_lead": True},
        "version_B": {"mode": "E2", "solo_mode": "melodic_v2", "style": "metal", "preserve_source_lead": True, "riff_selector": None},
        "input_pipeline": {
            "meter_validation": "pilot_data.read_parts_for_window(raw, start_bar, bars) -- native downbeat-aligned 4/4 window only; no 3/4, 6/8, or misaligned meter forcing",
            "lead_selection": "band_cover.select_lead_key_for_window(parts, None, start_bar, bars) -- full-song lead if active in window, deterministic window-active fallback otherwise",
            "full_song_solo_guard": "only runs when full-song pilot_data.read_parts(raw) is pure 4/4",
        },
        "shared_solo_slot_rule": "source_aware.find_solo_window(notes, counts, bars, solo_bars=4)",
    }
    (OUT / "frozen_config.json").write_text(json.dumps(frozen_cfg, indent=2) + "\n", encoding="utf-8")

    # 2. Load manifest, approved windows, v1 baseline, and Stage 1 diagnosis
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    prev_scores = json.loads(PREV_SCORES.read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    v1_status_map = {}
    with (V1_OUT / "coverage_status.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            v1_status_map[r["group_key"]] = r
    v1_paired = json.loads((V1_OUT / "paired_scores_A_vs_B.json").read_text(encoding="utf-8"))
    v1_eval_ids = {c["id"] for c in v1_paired["cases"]}

    diag42_map = {}
    diag42_path = OUT / "gap_diagnosis_42.csv"
    if diag42_path.is_file():
        with diag42_path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                diag42_map[r["group_key"]] = r["diagnosis_category"]

    # Re-verify provenance audit
    prov_audit, excluded_overlap_groups = run_provenance_audit(manifest)
    (OUT / "provenance_audit.json").write_text(json.dumps(prov_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Provenance] hash_verified={prov_audit['screened_70_hash_verified']}/70 "
        f"excluded_overlap={len(excluded_overlap_groups)} "
        f"train_overlaps={len(prov_audit['exact_or_group_or_artist_title_overlaps_with_clean_train'])}"
    )

    # 3. Run fixed A vs B across all 70 groups with repaired shared input pipeline
    planner = band_cover.load_planner(CLEAN_CKPT)
    coverage_rows = []
    scored_rows = []
    solo_full_rows = []
    midi_inventory = []

    t_start = time.perf_counter()
    for row in manifest:
        gk = row["group_key_v2"]
        safe = gk.replace(":", "_")
        src_path = PKG / row["midi_file"]
        part = row["partition"]
        win = win_by_group.get(gk)
        v1_s = v1_status_map.get(gk, {})
        diag_cat = diag42_map.get(gk, "v1_evaluated")

        if gk in excluded_overlap_groups:
            coverage_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                "v2_status": "excluded_overlap", "v2_reason": "excluded_overlap_in_splits",
                "cohort": "excluded", "lead_selection_mode": "", "diagnosis_category": diag_cat,
            })
            continue
        if not src_path.is_file() or win is None:
            coverage_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                "v2_status": "skipped_missing_input", "v2_reason": "missing_midi_or_window",
                "cohort": "excluded", "lead_selection_mode": "", "diagnosis_category": diag_cat,
            })
            continue

        start_bar = int(win["start_bar"])
        bars = int(win["bars"])
        raw = src_path.read_bytes()
        parts, win_reason = read_parts_for_window(raw, start_bar, bars)
        if not parts:
            coverage_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                "v2_status": "excluded_non_4_4_or_misaligned_window", "v2_reason": win_reason,
                "cohort": "excluded", "lead_selection_mode": "", "diagnosis_category": diag_cat,
            })
            continue

        try:
            lead_key, lead_mode = band_cover.select_lead_key_for_window(parts, None, start_bar, bars)
            all_lead = monophonic(parts[lead_key])
            src_mid = MidiFile(src_path)
            tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
            tempo = int(np.clip(tempo, 30, 300))

            start_step = (start_bar - 1) * 16
            end_step = start_step + bars * 16
            win_lead = [(pos - start_step, p, min(d, end_step - pos)) for pos, p, d in all_lead if start_step <= pos < end_step]
            if not win_lead:
                coverage_rows.append({
                    "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                    "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                    "v2_status": "excluded_no_active_lead_in_window",
                    "v2_reason": f"no_lead_notes_in_bars_{start_bar}_{start_bar+bars-1}",
                    "cohort": "excluded", "lead_selection_mode": lead_mode, "diagnosis_category": diag_cat,
                })
                continue

            gdir = MID_8_DIR / safe
            gdir.mkdir(parents=True, exist_ok=True)
            mid_a = gdir / "A_modeE.mid"
            mid_b = gdir / "B_modeE2.mid"
            ref_mid = gdir / "reference_restored.mid"

            band_cover.write_source_aware_cover(
                mid_a, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
                mode="E", start_bar=start_bar, use_markers=False, full_song=False,
                add_solo=False, solo_mode="phrased", preserve_source_lead=True,
            )
            band_cover.write_source_aware_cover(
                mid_b, planner, src_mid, parts, lead_key, win_lead, bars, tempo, "metal",
                mode="E2", start_bar=start_bar, use_markers=False, full_song=False,
                add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
            )

            guitar_tracks, _ = restore_reference(src_path, ref_mid, start_bar, bars)
            case = {
                "id": gk,
                "bars": bars,
                "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": guitar_tracks},
                "rule_based": generated_spec(mid_a),
                "learned": generated_spec(mid_b),
            }
            scored = score_case(OUT, case)
            conds = {
                "reference": scored["conditions"]["reference"],
                "A_modeE": scored["conditions"]["rule_based"],
                "B_modeE2": scored["conditions"]["learned"],
            }
            sym_a = symbolic_midi_check(mid_a, src_path, lead_key, start_bar, bars)
            sym_b = symbolic_midi_check(mid_b, src_path, lead_key, start_bar, bars)
            cohort = "previous_28" if gk in v1_eval_ids else "newly_added"
            scored_rows.append({
                "id": gk,
                "cohort": cohort,
                "diagnosis_category": diag_cat,
                "lead_selection_mode": lead_mode,
                "partition": part,
                "artist": row["artist"],
                "title": row["title"],
                "composition_id": row["composition_id"],
                "window": win,
                "chord_reference": scored["chord_reference"],
                "chord_reference_note": "chords inferred from restored source MIDI, not hand-labelled",
                "conditions": conds,
                "motif_check": {
                    "A_lead_exact_match": sym_a["lead_exact_match"],
                    "B_lead_exact_match": sym_b["lead_exact_match"],
                    "A_tempo_exact_match": sym_a["tempo_map_exact_match"],
                    "B_tempo_exact_match": sym_b["tempo_map_exact_match"],
                    "A_overlaps_or_dangling": sym_a["same_pitch_overlaps_non_lead"] + sym_a["dangling_unclosed_notes"],
                    "B_overlaps_or_dangling": sym_b["same_pitch_overlaps_non_lead"] + sym_b["dangling_unclosed_notes"],
                },
            })
            midi_inventory.extend([
                {"group_key": gk, "cohort": cohort, "scope": "screened_8bar", "condition": "reference", "path": str(ref_mid)},
                {"group_key": gk, "cohort": cohort, "scope": "screened_8bar", "condition": "A_modeE", "path": str(mid_a)},
                {"group_key": gk, "cohort": cohort, "scope": "screened_8bar", "condition": "B_modeE2", "path": str(mid_b)},
            ])
            coverage_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                "v2_status": "evaluated", "v2_reason": f"ok ({lead_mode})",
                "cohort": cohort, "lead_selection_mode": lead_mode, "diagnosis_category": diag_cat,
            })

            # --- Part 3b: Full-song solo impact ONLY on pure full-song 4/4 MIDIs ---
            full_44_parts = read_parts(raw)
            if full_44_parts:
                try:
                    full_lead_key = band_cover.select_lead_key(full_44_parts, None)
                    full_lead = monophonic(full_44_parts[full_lead_key])
                    total_bars = ceil(max(pos + d for ns in full_44_parts.values() for pos, _, d in ns) / 16)
                    full_counts = sa.bar_activity(full_44_parts, full_lead_key, total_bars)
                    shared_solo_win = sa.find_solo_window(full_lead, full_counts, total_bars, solo_bars=4)
                    if shared_solo_win is not None:
                        fdir = MID_FULL_DIR / safe
                        fdir.mkdir(parents=True, exist_ok=True)
                        fa_mid = fdir / "A_modeE_phrased_full.mid"
                        fb_mid = fdir / "B_modeE2_melodic_v2_full.mid"
                        band_cover.write_source_aware_cover(
                            fa_mid, planner, src_mid, full_44_parts, full_lead_key, full_lead, total_bars, tempo, "metal",
                            mode="E", start_bar=1, use_markers=False, full_song=True,
                            add_solo=True, solo_mode="phrased", preserve_source_lead=True,
                        )
                        band_cover.write_source_aware_cover(
                            fb_mid, planner, src_mid, full_44_parts, full_lead_key, full_lead, total_bars, tempo, "metal",
                            mode="E2", start_bar=1, use_markers=False, full_song=True,
                            add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
                        )
                        fsym_a = symbolic_midi_check(fa_mid, src_path, full_lead_key, 1, total_bars)
                        fsym_b = symbolic_midi_check(fb_mid, src_path, full_lead_key, 1, total_bars)
                        sm_a = detailed_solo_metrics(fa_mid, shared_solo_win, full_lead)
                        sm_b = detailed_solo_metrics(fb_mid, shared_solo_win, full_lead)
                        solo_full_rows.append({
                            "group_key": gk,
                            "cohort": cohort,
                            "partition": part,
                            "artist": row["artist"],
                            "title": row["title"],
                            "total_bars": total_bars,
                            "shared_solo_window_one_based": list(shared_solo_win),
                            "A_symbolic_clean": (
                                fsym_a["lead_exact_match"] and fsym_a["tempo_map_exact_match"]
                                and fsym_a["dangling_unclosed_notes"] == 0 and fsym_a["same_pitch_overlaps_non_lead"] == 0
                                and not fsym_a["solo_lead_overlap_bars"] and sm_a.get("pitchwheel_ends_at_zero", True)
                            ),
                            "B_symbolic_clean": (
                                fsym_b["lead_exact_match"] and fsym_b["tempo_map_exact_match"]
                                and fsym_b["dangling_unclosed_notes"] == 0 and fsym_b["same_pitch_overlaps_non_lead"] == 0
                                and not fsym_b["solo_lead_overlap_bars"] and sm_b.get("pitchwheel_ends_at_zero", True)
                            ),
                            "A_phrased_solo": sm_a,
                            "B_melodic_v2_solo": sm_b,
                        })
                        midi_inventory.extend([
                            {"group_key": gk, "cohort": cohort, "scope": "full_song_solo", "condition": "A_modeE_phrased", "path": str(fa_mid)},
                            {"group_key": gk, "cohort": cohort, "scope": "full_song_solo", "condition": "B_modeE2_melodic_v2", "path": str(fb_mid)},
                        ])
                except Exception as solo_exc:
                    solo_full_rows.append({
                        "group_key": gk, "cohort": cohort, "partition": part,
                        "artist": row["artist"], "title": row["title"],
                        "solo_eval_error": f"{type(solo_exc).__name__}: {solo_exc}",
                    })

        except Exception as exc:
            coverage_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "v1_status": v1_s.get("status", ""), "v1_reason": v1_s.get("reason", ""),
                "v2_status": "excluded_runtime_error", "v2_reason": f"{type(exc).__name__}: {exc}",
                "cohort": "excluded", "lead_selection_mode": "", "diagnosis_category": diag_cat,
            })

    elapsed = round(time.perf_counter() - t_start, 2)
    v2_by_id = {r["id"]: r for r in scored_rows}
    prev28_repro = verify_prev28_reproduction(v1_paired["cases"], v2_by_id)

    prev28_rows = [r for r in scored_rows if r["cohort"] == "previous_28"]
    new_rows = [r for r in scored_rows if r["cohort"] == "newly_added"]

    def cohort_block(rows_sub):
        return {
            "overall": summarize_paired(rows_sub),
            "by_partition": {p: summarize_paired([r for r in rows_sub if r["partition"] == p]) for p in PARTITIONS},
        }

    screened_summary = {
        "elapsed_s": elapsed,
        "manifest_total": len(manifest),
        "v1_status_counts": dict(Counter(r["v1_status"] for r in coverage_rows)),
        "v2_status_counts": dict(Counter(r["v2_status"] for r in coverage_rows)),
        "cohort_counts": dict(Counter(r["cohort"] for r in coverage_rows)),
        "newly_added_by_diagnosis_category": dict(Counter(r["diagnosis_category"] for r in new_rows)),
        "excluded_by_diagnosis_category": dict(Counter(r["diagnosis_category"] for r in coverage_rows if r["cohort"] == "excluded")),
        "previous_28_reproduction_check": prev28_repro,
        "previous_28": cohort_block(prev28_rows),
        "newly_added": cohort_block(new_rows),
        "combined": cohort_block(scored_rows),
    }

    # Aggregate full-song solo metrics
    valid_solo = [r for r in solo_full_rows if "A_phrased_solo" in r]
    solo_errors = [r for r in solo_full_rows if "solo_eval_error" in r]
    solo_summary = {
        "songs_with_shared_4bar_solo_slot": len(valid_solo),
        "solo_eval_errors": len(solo_errors),
        "previous_28_solo_slots": sum(1 for r in valid_solo if r["cohort"] == "previous_28"),
        "newly_added_pure_4_4_solo_slots": sum(1 for r in valid_solo if r["cohort"] == "newly_added"),
        "A_all_symbolic_clean": f"{sum(r['A_symbolic_clean'] for r in valid_solo)}/{len(valid_solo)}",
        "B_all_symbolic_clean": f"{sum(r['B_symbolic_clean'] for r in valid_solo)}/{len(valid_solo)}",
        "A_mean_note_count": round(float(np.mean([r["A_phrased_solo"]["note_count"] for r in valid_solo])), 2) if valid_solo else None,
        "B_mean_note_count": round(float(np.mean([r["B_melodic_v2_solo"]["note_count"] for r in valid_solo])), 2) if valid_solo else None,
        "A_mean_rest_ratio": round(float(np.mean([r["A_phrased_solo"]["rest_ratio"] for r in valid_solo])), 3) if valid_solo else None,
        "B_mean_rest_ratio": round(float(np.mean([r["B_melodic_v2_solo"]["rest_ratio"] for r in valid_solo])), 3) if valid_solo else None,
        "A_mean_clearance_beats": round(float(np.mean([r["A_phrased_solo"]["clearance_before_band_reentry_beats"] for r in valid_solo])), 2) if valid_solo else None,
        "B_mean_clearance_beats": round(float(np.mean([r["B_melodic_v2_solo"]["clearance_before_band_reentry_beats"] for r in valid_solo])), 2) if valid_solo else None,
        "A_mean_pitchwheel_events": round(float(np.mean([r["A_phrased_solo"]["pitchwheel_events"] for r in valid_solo])), 1) if valid_solo else None,
        "B_mean_pitchwheel_events": round(float(np.mean([r["B_melodic_v2_solo"]["pitchwheel_events"] for r in valid_solo])), 1) if valid_solo else None,
    }

    stage4_check = check_stage4_protocol_and_calibration()

    (OUT / "screened_70_summary_v2.json").write_text(json.dumps(screened_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "paired_scores_A_vs_B_v2.json").write_text(json.dumps({"groups_scored": len(scored_rows), "cases": scored_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "full_song_solo_eval_v2.json").write_text(json.dumps({"summary": solo_summary, "songs": solo_full_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "stage4_final_test_and_calibration.json").write_text(json.dumps(stage4_check, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (OUT / "coverage_comparison_v1_vs_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()))
        w.writeheader()
        w.writerows(coverage_rows)

    with (OUT / "per_group_paired_scores_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["group_key", "cohort", "diagnosis_category", "lead_selection_mode", "partition", "artist", "title", "chord_reference", "condition"] + list(METRICS) + ["lead_exact_match", "tempo_exact_match"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in scored_rows:
            for cname in ("reference", "A_modeE", "B_modeE2"):
                c = r["conditions"][cname]
                lm = "" if cname == "reference" else r["motif_check"]["A_lead_exact_match" if cname == "A_modeE" else "B_lead_exact_match"]
                tm = "" if cname == "reference" else r["motif_check"]["A_tempo_exact_match" if cname == "A_modeE" else "B_tempo_exact_match"]
                w.writerow([r["id"], r["cohort"], r["diagnosis_category"], r["lead_selection_mode"], r["partition"], r["artist"], r["title"], r["chord_reference"], cname] + ["" if g(c) is None else f"{g(c):.6f}" for g in METRICS.values()] + [lm, tm])

    with (OUT / "midi_inventory_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group_key", "cohort", "scope", "condition", "path"])
        w.writeheader()
        w.writerows(midi_inventory)

    print(f"[Done in {elapsed}s] v2_status={screened_summary['v2_status_counts']} cohorts={screened_summary['cohort_counts']}")
    print(f"[Prev-28 Repro] exact_match={prev28_repro['n_exact_match_in_v2']}/{prev28_repro['n_v1_evaluated']} changed={prev28_repro['n_changed_or_missing']}")
    print("[Newly Added 8-bar A vs B]:", json.dumps(screened_summary["newly_added"]["overall"], indent=2))
    print("[Combined 8-bar A vs B]:", json.dumps(screened_summary["combined"]["overall"], indent=2))
    print("[Full-song Solo A vs B]:", json.dumps(solo_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
