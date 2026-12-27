"""Integration Evaluation v1:
1. Freeze versions A (Mode E + phrased) and B (rule-based Mode E2 + melodic_v2), clean planner only.
2. Full provenance & overlap audit (SHA-256, group_key_v2, composition_id, canonical artist/title aliases, excluded_overlap).
3. Run 70-group screened comparison (A vs B) on approved 8-bar windows using existing score_screened_midi.score_case
   + motif/lead preservation, AND separate full-song solo evaluation on songs with a shared natural solo slot.
4. Check v2 final test protocol, 3 calibration human labels, and 75% transition target status.
Purely symbolic (ZERO WAV/MP3 rendering, ZERO new training).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from mido import MidiFile, tempo2bpm

import diagnose_stage1_musicality as diag1
from prepare_screened_bundle import generated_spec, restore_reference
from run_v3_symbolic_evaluation import detailed_solo_metrics, symbolic_midi_check
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PKG = P / "screened_eval_handoff/screened_eval_handoff"
PREV_SCORES = H / "outputs/screened_eval_full/scores/paired_scores.json"
CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
CLEAN_DS = H / "outputs/clean_band_v2/dataset"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"

OUT = H / "outputs/arrangement_integration_eval_v1"
MID_8_DIR = OUT / "screened_8bar_midis"
MID_FULL_DIR = OUT / "full_song_solo_midis"

PARTITIONS = ("motif_eval", "cover_eval_target", "cover_eval_non_target")
METRICS = {
    "root_accuracy": lambda c: c["root_accuracy"],
    "root_and_major_minor_accuracy": lambda c: c["root_and_major_minor_accuracy"],
    "bar_activity_correlation": lambda c: c["bar_activity_correlation"],
    "accent_f1": lambda c: c["accent_f1"],
    "riff_repeat_f1": lambda c: c["riff_consistency"]["mean_f1"],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(text: str) -> str:
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(text or "").lower())
    s = re.sub(r"\.\d+$|\b(ver|version|v)\s*\d+\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def git_info() -> dict:
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=H, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=H, text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=H, text=True).splitlines()
    return {"branch": branch, "commit": rev, "working_tree_changes_count": len(status), "working_tree_status": status}


def run_provenance_audit(manifest: list[dict]) -> tuple[dict, set[str]]:
    """Audit all 70 screened groups against clean_band_v2 training manifest and unified-v1 splits."""
    splits_df = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet")
    clean_audit = json.loads((CLEAN_DS / "clean_dataset_audit.json").read_text(encoding="utf-8"))
    with (CLEAN_DS / "clean_songs_manifest.csv").open(encoding="utf-8", newline="") as f:
        clean_rows = list(csv.DictReader(f))

    # Build lookup sets ONLY for retained clean_band_v2 songs (train/val/test, NOT excluded)
    retained = [r for r in clean_rows if r.get("split", "") in ("train", "val", "test")]
    tr_md5 = {r.get("md5", "").lower() for r in retained if r.get("md5")}
    tr_sha = {r.get("sha256", "").lower() for r in retained if r.get("sha256")}
    tr_grp = {r.get("group_key_v2", "") for r in retained if r.get("group_key_v2")}
    tr_cid = {r.get("composition_id", "") for r in retained if r.get("composition_id")}
    tr_artist_title = set()
    tr_title_only = defaultdict(list)
    for r in retained:
        a, t = canon(r.get("canonical_artist", "") or r.get("artist", "")), canon(r.get("canonical_title", "") or r.get("title", ""))
        if a and t:
            tr_artist_title.add((a, t))
        if len(t) >= 6:
            tr_title_only[t].append((r.get("group_key_v2", ""), a, t))

    # Map group_key_v2 -> splits present in unified-v1.splits.v2.parquet
    grp_splits = defaultdict(set)
    for _, sr in splits_df.iterrows():
        grp_splits[str(sr["group_key_v2"])].add(str(sr["split"]))

    hash_mismatches = []
    missing_midis = []
    overlap_hits = []
    title_alias_warnings = []
    excluded_overlap_groups = set()

    for row in manifest:
        gk = row["group_key_v2"]
        mp = PKG / row["midi_file"]
        if not mp.is_file():
            missing_midis.append(gk)
        else:
            actual_sha = sha256_file(mp)
            if actual_sha.lower() != row["source_midi_sha256"].lower():
                hash_mismatches.append({"group_key": gk, "expected": row["source_midi_sha256"], "actual": actual_sha})

        if "excluded_overlap" in grp_splits.get(gk, set()) or row["partition"] == "excluded_overlap":
            excluded_overlap_groups.add(gk)

        reasons = []
        if row["source_md5"].lower() in tr_md5:
            reasons.append("md5")
        if row["source_midi_sha256"].lower() in tr_sha:
            reasons.append("sha256")
        if gk in tr_grp:
            reasons.append("group_key_v2")
        if row["composition_id"] in tr_cid:
            reasons.append("composition_id")
        ca, ct = canon(row["artist"]), canon(row["title"])
        if (ca, ct) in tr_artist_title:
            reasons.append("canonical_artist_title")
        if reasons:
            overlap_hits.append({"group_key": gk, "artist": row["artist"], "title": row["title"], "reasons": reasons})
        elif len(ct) >= 6 and ct in tr_title_only:
            # Same normalized title by different artist -> flag transparently as possible alias/cover for audit
            title_alias_warnings.append({
                "group_key": gk,
                "artist": row["artist"],
                "title": row["title"],
                "matching_retained_entries": tr_title_only[ct][:3],
            })

    audit = {
        "planner_checkpoint": str(CLEAN_CKPT),
        "planner_sha256": sha256_file(CLEAN_CKPT),
        "planner_sha256_matches_expected": sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA,
        "planner_fine_tuning_manifest": None,
        "planner_fine_tuning_note": "band_planner_clean_v2.pt was trained from scratch on clean-band-v2-from-labeled-v3 ONLY; POP909-CL fine-tuning was NOT applied.",
        "clean_training_manifest": str(CLEAN_DS / "clean_songs_manifest.csv"),
        "clean_training_retained_files": len(retained),
        "clean_training_unmatched_files": clean_audit.get("unmatched_files", 0),
        "clean_training_fingerprint_coverage_note": "226/226 reserved MIDI files found on disk; 164 parsed as 4/4 for R5 melody fingerprint, 62 non-4/4 or unparsed covered by R1-R4 id/hash/title rules only.",
        "screened_70_hash_verified": len(manifest) - len(missing_midis) - len(hash_mismatches),
        "screened_70_missing_midis": missing_midis,
        "screened_70_hash_mismatches": hash_mismatches,
        "excluded_overlap_groups_in_manifest": sorted(excluded_overlap_groups),
        "exact_or_group_or_artist_title_overlaps_with_clean_train": overlap_hits,
        "possible_different_artist_title_matches_flagged": title_alias_warnings,
    }
    return audit, excluded_overlap_groups


def summarize_paired(rows: list[dict]) -> dict:
    res: dict = {"n_songs": len(rows), "metrics": {}}
    for m_name, getter in METRICS.items():
        paired = []
        for r in rows:
            va = getter(r["conditions"]["A_modeE"])
            vb = getter(r["conditions"]["B_modeE2"])
            if va is not None and vb is not None:
                paired.append((va, vb))
        a_all = [getter(r["conditions"]["A_modeE"]) for r in rows if getter(r["conditions"]["A_modeE"]) is not None]
        b_all = [getter(r["conditions"]["B_modeE2"]) for r in rows if getter(r["conditions"]["B_modeE2"]) is not None]
        a_mean = float(np.mean([x[0] for x in paired])) if paired else None
        b_mean = float(np.mean([x[1] for x in paired])) if paired else None
        wins_b = sum(1 for a, b in paired if b > a + 1e-9)
        wins_a = sum(1 for a, b in paired if a > b + 1e-9)
        ties = len(paired) - wins_a - wins_b
        res["metrics"][m_name] = {
            "n_valid_pairs": len(paired),
            "n_measurable_A": len(a_all),
            "n_measurable_B": len(b_all),
            "A_modeE_mean": round(a_mean, 4) if a_mean is not None else None,
            "B_modeE2_mean": round(b_mean, 4) if b_mean is not None else None,
            "delta_B_minus_A": round(b_mean - a_mean, 4) if (a_mean is not None and b_mean is not None) else None,
            "B_better_count": wins_b,
            "A_better_count": wins_a,
            "ties": ties,
        }
    # Motif / lead preservation counts
    res["lead_exact_match_A"] = f"{sum(r['motif_check']['A_lead_exact_match'] for r in rows)}/{len(rows)}"
    res["lead_exact_match_B"] = f"{sum(r['motif_check']['B_lead_exact_match'] for r in rows)}/{len(rows)}"
    res["tempo_exact_match_A"] = f"{sum(r['motif_check']['A_tempo_exact_match'] for r in rows)}/{len(rows)}"
    res["tempo_exact_match_B"] = f"{sum(r['motif_check']['B_tempo_exact_match'] for r in rows)}/{len(rows)}"
    return res


def check_stage4_protocol_and_calibration() -> dict:
    calib_dir = PKG / "calibration"
    calib_files = [str(p.relative_to(PKG)) for p in sorted(calib_dir.rglob("*")) if p.is_file()] if calib_dir.exists() else []
    # Check if any filled human calibration annotation files exist anywhere in DL-project-handoff or screened_eval_handoff
    filled_ann = [
        str(p) for base in (H, PKG) for p in base.rglob("*MB-DEV-*.json")
        if p.is_file() and "template" not in p.name.lower()
    ]
    return {
        "v2_final_test_executed": False,
        "v2_final_test_reason": (
            "No team-signed v2 final test protocol or filled independent human calibration annotations exist locally. "
            "Per protocol, v2 final test remains CLOSED and was NOT executed."
        ),
        "calibration_3_songs_files_found": calib_files,
        "filled_human_calibration_annotations_found": filled_ann,
        "calibration_inter_annotator_agreement": "ölçülemedi (iki bağımsız insan etiketi yok)",
        "transition_75pct_target_status": "ölçülemedi",
        "transition_75pct_note": (
            "No permitted human-labeled transition dataset exists locally. "
            "The blank 12-row v3 CSV (transition_annotation_candidates.csv) is NOT counted as evaluation labels."
        ),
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
        "shared_solo_slot_rule": "source_aware.find_solo_window(notes, counts, bars, solo_bars=4)",
    }
    (OUT / "frozen_config.json").write_text(json.dumps(frozen_cfg, indent=2) + "\n", encoding="utf-8")

    # 2. Load 70-group manifest & approved windows, run provenance audit
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    prev_scores = json.loads(PREV_SCORES.read_text(encoding="utf-8"))
    win_by_group = {c["id"]: c["window"] for c in prev_scores["cases"]}

    prov_audit, excluded_overlap_groups = run_provenance_audit(manifest)
    (OUT / "provenance_audit.json").write_text(json.dumps(prov_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Provenance] hash_verified={prov_audit['screened_70_hash_verified']}/70 "
        f"excluded_overlap={len(excluded_overlap_groups)} "
        f"train_overlaps={len(prov_audit['exact_or_group_or_artist_title_overlaps_with_clean_train'])} "
        f"title_alias_warnings={len(prov_audit['possible_different_artist_title_matches_flagged'])}"
    )

    # 3. Run 70-group screened comparison (A vs B) + separate full-song solo evaluation
    planner = band_cover.load_planner(CLEAN_CKPT)
    status_rows = []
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

        if gk in excluded_overlap_groups:
            status_rows.append({"group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"], "status": "excluded_overlap", "reason": "excluded_overlap_in_splits"})
            continue
        if not src_path.is_file() or win is None:
            status_rows.append({"group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"], "status": "skipped_missing_input", "reason": "missing_midi_or_window"})
            continue

        try:
            raw = src_path.read_bytes()
            parts = read_parts(raw)
            lead_key = band_cover.select_lead_key(parts, None)
            all_lead = monophonic(parts[lead_key])
            src_mid = MidiFile(src_path)
            tempo = next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120)
            tempo = int(np.clip(tempo, 30, 300))

            start_bar = int(win["start_bar"])
            bars = int(win["bars"])
            start_step = (start_bar - 1) * 16
            end_step = start_step + bars * 16
            win_lead = [(pos - start_step, p, min(d, end_step - pos)) for pos, p, d in all_lead if start_step <= pos < end_step]
            if not win_lead:
                status_rows.append({"group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"], "status": "skipped_empty_lead_window", "reason": f"no_lead_notes_in_bars_{start_bar}_{start_bar+bars-1}"})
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

            guitar_tracks, restored_channels = restore_reference(src_path, ref_mid, start_bar, bars)
            case = {
                "id": gk,
                "bars": bars,
                "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_mid), "lead_tracks": [], "riff_tracks": guitar_tracks},
                "rule_based": generated_spec(mid_a),  # slot 1 = Version A (Mode E)
                "learned": generated_spec(mid_b),     # slot 2 = Version B (Mode E2)
            }
            scored = score_case(OUT, case)
            # Rename condition keys clearly to A_modeE and B_modeE2
            conds = {
                "reference": scored["conditions"]["reference"],
                "A_modeE": scored["conditions"]["rule_based"],
                "B_modeE2": scored["conditions"]["learned"],
            }
            sym_a = symbolic_midi_check(mid_a, src_path, lead_key, start_bar, bars)
            sym_b = symbolic_midi_check(mid_b, src_path, lead_key, start_bar, bars)
            scored_rows.append({
                "id": gk,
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
                {"group_key": gk, "scope": "screened_8bar", "condition": "reference", "path": str(ref_mid)},
                {"group_key": gk, "scope": "screened_8bar", "condition": "A_modeE", "path": str(mid_a)},
                {"group_key": gk, "scope": "screened_8bar", "condition": "B_modeE2", "path": str(mid_b)},
            ])
            status_rows.append({"group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"], "status": "evaluated", "reason": "ok"})

            # --- Part 3b: Full-song solo impact (ONLY on songs with a shared natural >=4-bar silent-lead gap!) ---
            try:
                total_bars = ceil(max(pos + d for ns in parts.values() for pos, _, d in ns) / 16)
                full_counts = sa.bar_activity(parts, lead_key, total_bars)
                shared_solo_win = sa.find_solo_window(all_lead, full_counts, total_bars, solo_bars=4)
                if shared_solo_win is not None:
                    fdir = MID_FULL_DIR / safe
                    fdir.mkdir(parents=True, exist_ok=True)
                    fa_mid = fdir / "A_modeE_phrased_full.mid"
                    fb_mid = fdir / "B_modeE2_melodic_v2_full.mid"
                    band_cover.write_source_aware_cover(
                        fa_mid, planner, src_mid, parts, lead_key, all_lead, total_bars, tempo, "metal",
                        mode="E", start_bar=1, use_markers=False, full_song=True,
                        add_solo=True, solo_mode="phrased", preserve_source_lead=True,
                    )
                    band_cover.write_source_aware_cover(
                        fb_mid, planner, src_mid, parts, lead_key, all_lead, total_bars, tempo, "metal",
                        mode="E2", start_bar=1, use_markers=False, full_song=True,
                        add_solo=True, solo_mode="melodic_v2", preserve_source_lead=True,
                    )
                    fsym_a = symbolic_midi_check(fa_mid, src_path, lead_key, 1, total_bars)
                    fsym_b = symbolic_midi_check(fb_mid, src_path, lead_key, 1, total_bars)
                    sm_a = detailed_solo_metrics(fa_mid, shared_solo_win, all_lead)
                    sm_b = detailed_solo_metrics(fb_mid, shared_solo_win, all_lead)
                    solo_full_rows.append({
                        "group_key": gk,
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
                        {"group_key": gk, "scope": "full_song_solo", "condition": "A_modeE_phrased", "path": str(fa_mid)},
                        {"group_key": gk, "scope": "full_song_solo", "condition": "B_modeE2_melodic_v2", "path": str(fb_mid)},
                    ])
            except Exception as solo_exc:
                solo_full_rows.append({
                    "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                    "solo_eval_error": f"{type(solo_exc).__name__}: {solo_exc}",
                })

        except Exception as exc:
            status_rows.append({
                "group_key": gk, "partition": part, "artist": row["artist"], "title": row["title"],
                "status": "skipped_parse_or_runtime", "reason": f"{type(exc).__name__}: {exc}",
            })

    elapsed = round(time.perf_counter() - t_start, 2)
    status_counts = dict(Counter(r["status"] for r in status_rows))

    # Aggregate 8-bar screened metrics (overall + by partition)
    screened_summary = {
        "elapsed_s": elapsed,
        "manifest_total": len(manifest),
        "status_counts": status_counts,
        "overall": summarize_paired(scored_rows),
        "by_partition": {p: summarize_paired([r for r in scored_rows if r["partition"] == p]) for p in PARTITIONS},
    }

    # Aggregate full-song solo metrics
    valid_solo_rows = [r for r in solo_full_rows if "A_phrased_solo" in r]
    solo_errors = [r for r in solo_full_rows if "solo_eval_error" in r]
    solo_summary = {
        "songs_with_shared_4bar_solo_slot": len(valid_solo_rows),
        "solo_eval_errors": len(solo_errors),
        "A_all_symbolic_clean": f"{sum(r['A_symbolic_clean'] for r in valid_solo_rows)}/{len(valid_solo_rows)}",
        "B_all_symbolic_clean": f"{sum(r['B_symbolic_clean'] for r in valid_solo_rows)}/{len(valid_solo_rows)}",
        "A_mean_note_count": round(float(np.mean([r["A_phrased_solo"]["note_count"] for r in valid_solo_rows])), 2) if valid_solo_rows else None,
        "B_mean_note_count": round(float(np.mean([r["B_melodic_v2_solo"]["note_count"] for r in valid_solo_rows])), 2) if valid_solo_rows else None,
        "A_mean_rest_ratio": round(float(np.mean([r["A_phrased_solo"]["rest_ratio"] for r in valid_solo_rows])), 3) if valid_solo_rows else None,
        "B_mean_rest_ratio": round(float(np.mean([r["B_melodic_v2_solo"]["rest_ratio"] for r in valid_solo_rows])), 3) if valid_solo_rows else None,
        "A_mean_clearance_beats": round(float(np.mean([r["A_phrased_solo"]["clearance_before_band_reentry_beats"] for r in valid_solo_rows])), 2) if valid_solo_rows else None,
        "B_mean_clearance_beats": round(float(np.mean([r["B_melodic_v2_solo"]["clearance_before_band_reentry_beats"] for r in valid_solo_rows])), 2) if valid_solo_rows else None,
        "A_mean_pitchwheel_events": round(float(np.mean([r["A_phrased_solo"]["pitchwheel_events"] for r in valid_solo_rows])), 1) if valid_solo_rows else None,
        "B_mean_pitchwheel_events": round(float(np.mean([r["B_melodic_v2_solo"]["pitchwheel_events"] for r in valid_solo_rows])), 1) if valid_solo_rows else None,
    }

    # Stage 4 protocol & calibration check
    stage4_check = check_stage4_protocol_and_calibration()

    # Save all deliverables
    (OUT / "screened_70_summary.json").write_text(json.dumps(screened_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "paired_scores_A_vs_B.json").write_text(json.dumps({"groups_scored": len(scored_rows), "cases": scored_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "full_song_solo_eval.json").write_text(json.dumps({"summary": solo_summary, "songs": solo_full_rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "stage4_final_test_and_calibration.json").write_text(json.dumps(stage4_check, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write CSVs: coverage_status.csv, per_group_paired_scores.csv, midi_inventory.csv
    with (OUT / "coverage_status.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group_key", "partition", "artist", "title", "status", "reason"])
        w.writeheader()
        w.writerows(status_rows)

    with (OUT / "per_group_paired_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["group_key", "partition", "artist", "title", "chord_reference", "condition"] + list(METRICS) + ["lead_exact_match", "tempo_exact_match"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in scored_rows:
            for cname in ("reference", "A_modeE", "B_modeE2"):
                c = r["conditions"][cname]
                lm = "" if cname == "reference" else r["motif_check"]["A_lead_exact_match" if cname == "A_modeE" else "B_lead_exact_match"]
                tm = "" if cname == "reference" else r["motif_check"]["A_tempo_exact_match" if cname == "A_modeE" else "B_tempo_exact_match"]
                w.writerow([r["id"], r["partition"], r["artist"], r["title"], r["chord_reference"], cname] + ["" if g(c) is None else f"{g(c):.6f}" for g in METRICS.values()] + [lm, tm])

    with (OUT / "midi_inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group_key", "scope", "condition", "path"])
        w.writeheader()
        w.writerows(midi_inventory)

    print(f"[Done in {elapsed}s] status={status_counts}")
    print("[Overall 8-bar A vs B]:", json.dumps(screened_summary["overall"], indent=2))
    print("[Full-song Solo A vs B]:", json.dumps(solo_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
