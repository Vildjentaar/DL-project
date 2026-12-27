"""Step 5 (arrangement_joint_groove_v2): Paired-Data Audit, Official Lakh/MSD/SHS Metadata Pathway Check,
and 16-Composition Original Human Preference Pilot Template.

Strictly local, read-only over authorized project archives; zero copyrighted downloads; zero fabricated human scores.

Outputs:
  - outputs/arrangement_joint_groove_v2/paired_15_audit.csv
  - outputs/arrangement_joint_groove_v2/metadata_matching_audit.json
  - outputs/arrangement_joint_groove_v2/preference_template.csv
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs/arrangement_joint_groove_v2"

PAIR_CSV = H / "outputs/paired_metal_data_research/pair_candidates.csv"
LMD_PARQUET = P / "DL-project-upstream/outputs/comparable_manifests/lmd_tagtraum-v1.songs.parquet"
STAROCK_PARQUET = P / "data/data/manifests/starock-v1.songs.parquet"
UNIFIED_PARQUET = P / "screened_eval_handoff/screened_eval_handoff/data/unified-v1.splits.v2.parquet"
DATA_MIDI_DIR = P / "data/data"


def audit_prior_15_pairs() -> dict:
    """Explicitly partition the 15 clean pairs into 10 overlapping with old training vs 5 independent."""
    rows = list(csv.DictReader(PAIR_CSV.open("r", encoding="utf-8")))
    clean_15 = []
    counts = Counter()
    for r in rows:
        usable = str(r.get("section_alignment_and_roles_usable", "")).lower() == "true"
        rec_split = r.get("recommended_split_assignment", "")
        overlap = r.get("locked_split_overlap", "none")
        if not usable:
            counts["excluded_failed_funnel"] += 1
            continue
        if rec_split == "locked_eval_or_val_bound_no_train":
            counts["locked_eval_or_val_bound_8"] += 1
            continue
        # Part of the 15 clean (non-locked-val/eval) pairs!
        if overlap.strip().lower() == "none":
            cat = "independent_of_audited_train"
            tuning_allowed = False
            counts["clean_independent_of_audited_train_5"] += 1
        else:
            cat = "old_train_overlap"
            tuning_allowed = False  # Still research-only diagnostic, never for setting selection here
            counts["clean_old_train_overlap_10"] += 1
        clean_15.append({
            "candidate_id": r["candidate_id"],
            "composition_title": r["composition_title"],
            "composer_or_original_artist": r["composer_or_original_artist"],
            "public_domain_composition": r["public_domain_composition"],
            "source_id_md5": r["source_id"],
            "target_id_md5": r["target_id"],
            "target_artist": r["target_artist"],
            "overlap_category": cat,
            "audited_manifest_overlap_detail": overlap,
            "used_for_setting_selection": False,
            "tuning_allowed": tuning_allowed,
            "recommended_use": (
                "local_research_eval_independent_of_audited_train_CLOSED_for_tuning"
                if cat == "independent_of_audited_train"
                else "local_research_eval_seen_in_old_train_manifest"
            ),
            "key_shift_semitones": r["key_shift_semitones"],
            "dtw_chroma_cosine": r["dtw_chroma_cosine"],
            "bar_ratio_tgt_over_src": r["bar_ratio_tgt_over_src"],
        })

    assert counts["clean_old_train_overlap_10"] == 10, counts
    assert counts["clean_independent_of_audited_train_5"] == 5, counts

    out_csv = OUT / "paired_15_audit.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clean_15[0].keys()))
        w.writeheader()
        w.writerows(clean_15)
    return {
        "total_audited_candidates": len(rows),
        "counts": dict(counts),
        "independent_5_ids": [r["candidate_id"] for r in clean_15 if r["overlap_category"] == "independent_of_audited_train"],
        "old_train_overlap_10_ids": [r["candidate_id"] for r in clean_15 if r["overlap_category"] == "old_train_overlap"],
        "independent_5_used_in_setting_selection": False,
        "csv_path": str(out_csv),
    }


def audit_lakh_msd_shs_metadata_pathway() -> dict:
    """Verify official Lakh/MSD/SecondHandSongs metadata-only join pathway & count local authorized MIDI links."""
    df_lmd = pd.read_parquet(LMD_PARQUET)
    df_st = pd.read_parquet(STAROCK_PARQUET)
    df_uni = pd.read_parquet(UNIFIED_PARQUET)

    # Check if official metadata tables exist anywhere in Project
    found_meta = {}
    for fname in ("match_scores.json", "shs_dataset_train.txt", "shs_dataset_test.txt", "msd_tagtraum_cd2c.cls.zip"):
        hits = list(P.glob(f"**/{fname}"))
        found_meta[fname] = [str(p) for p in hits]

    lmd_shas = set(df_lmd["source_sha256"].dropna().astype(str))
    st_shas = set(df_st["source_sha256"].dropna().astype(str))
    uni_shas = set(df_uni["sha256"].dropna().astype(str))

    # Count lmd_tagtraum MSD track_ids whose exact SHA-256 maps to a local MIDI file in data/data (`starock`)
    st_sha_to_comp = df_st.groupby("source_sha256")["composition_id"].first().to_dict()
    lmd_in_starock = df_lmd[df_lmd["source_sha256"].isin(st_shas)].copy()
    local_disk_verified = 0
    for sha in lmd_in_starock["source_sha256"].unique():
        cid = st_sha_to_comp.get(sha, "")
        # starock composition_id is relative path inside data/data (e.g. Artist/Title.mid)
        if cid and (DATA_MIDI_DIR / cid).is_file():
            local_disk_verified += 1
        elif cid and (DATA_MIDI_DIR / f"{cid}.mid").is_file():
            local_disk_verified += 1

    # Also check unified split breakdown of lmd_tagtraum SHA-256 links
    lmd_uni = df_lmd[["composition_id", "source_sha256"]].merge(
        df_uni[["sha256", "split", "group_key_v2"]], left_on="source_sha256", right_on="sha256", how="inner"
    )
    uni_split_counts = dict(Counter(lmd_uni["split"].astype(str)))

    # Multi-track / 4-role stats among lmd_tagtraum records linked to local starock MIDIs
    st_linked_kept = int((lmd_in_starock["status"] == "kept").sum())
    st_linked_4roles = int(lmd_in_starock["has_all_four_roles"].sum())
    st_linked_3roles = int(lmd_in_starock["has_three_roles"].sum())

    # Count dedupe clusters in lmd_tagtraum (potential duplicate/same-work MSD track_id groups)
    lmd_multi_track_clusters = int((df_lmd.groupby("dedupe_group")["composition_id"].nunique() >= 2).sum())

    return {
        "official_metadata_join_pathway": {
            "step_1_work_cliques": {
                "source": "Million Song Dataset - SecondHandSongs (millionsongdataset.com/secondhand/)",
                "files": ["shs_dataset_train.txt", "shs_dataset_test.txt"],
                "content_type": "Plain-text metadata tables ONLY (SHS work clique -> MSD track_id 'TR...', ~2 MB; zero audio/MIDI)",
            },
            "step_2_msd_to_lakh_midi": {
                "source": "Lakh MIDI Dataset (colinraffel.com/projects/lmd/)",
                "files": ["match_scores.json"],
                "content_type": "JSON lookup mapping MSD track_id ('TR...') -> {MIDI_md5: alignment_confidence_score} (metadata ONLY; zero MIDI downloaded)",
            },
            "step_3_local_authorized_midi_join": {
                "local_key_targets": [
                    "GigaMIDI v2 Parquet/CSV keyed directly by `md5` (2,136,218 MIDIs; 5,890 metal-tagged; 19,062 rock-tagged)",
                    "data/data (`starock-v1.songs.parquet`) keyed by `source_sha256` (17,229 local authorized MIDIs)",
                    "lmd_tagtraum-v1.songs.parquet keyed by MSD `track_id` (`composition_id`) + `source_sha256` (2,437 Rock MSD tracks)",
                ],
                "copyrighted_downloads_performed": 0,
            },
        },
        "local_metadata_tables_presence": found_meta,
        "local_linkable_counts": {
            "lmd_tagtraum_msd_track_ids_total": int(len(df_lmd)),
            "lmd_tagtraum_msd_track_ids_kept_44": int((df_lmd["status"] == "kept").sum()),
            "lmd_tagtraum_multi_track_dedupe_clusters": lmd_multi_track_clusters,
            "lmd_msd_linked_to_local_starock_by_sha256": int(len(lmd_in_starock)),
            "lmd_msd_linked_to_local_starock_unique_sha256": int(lmd_in_starock["source_sha256"].nunique()),
            "lmd_msd_linked_to_local_starock_disk_verified": int(local_disk_verified),
            "lmd_msd_starock_linked_kept_44": st_linked_kept,
            "lmd_msd_starock_linked_has_4_roles": st_linked_4roles,
            "lmd_msd_starock_linked_has_3_roles": st_linked_3roles,
            "lmd_msd_linked_to_unified_v1_rows": int(len(lmd_uni)),
            "lmd_msd_linked_to_unified_v1_by_split": uni_split_counts,
            "direct_shs_clique_links_resolved_locally_now": 0,
            "blocking_missing_metadata_files": [k for k, v in found_meta.items() if not v and k in ("match_scores.json", "shs_dataset_train.txt", "shs_dataset_test.txt")],
        },
        "note": (
            "Without local `shs_dataset_{train,test}.txt` and `match_scores.json`, 0 SecondHandSongs cover cliques "
            "can be resolved live today; however, 494 MSD Rock track_ids in `lmd_tagtraum-v1` already link by exact "
            "SHA-256 to local authorized MIDIs in `data/data`, and GigaMIDI v2 carries exact MD5 keys ready for "
            "metadata-only join once those tiny official text/JSON tables are available locally."
        ),
    }


def write_preference_template() -> dict:
    """Create a clean 16-original-composition human preference pilot template (ZERO fabricated human scores!)."""
    # 16 diverse original composition slots (within 12-20 requested) for blind A/B/C preference evaluation
    specs = [
        ("ORIG-01", "Original Pop-Anthem Mid-Tempo", "pop_anthem", "E:min", 118, "4/4", 32, "Verse(1-8) -> PreChorus(9-12) -> Chorus(13-20) -> Verse(21-28) -> Outro(29-32)", "mid_to_high", "dev_original_pilot"),
        ("ORIG-02", "Original Synth-Drive Minor", "synth_pop", "D:min", 126, "4/4", 32, "Intro(1-4) -> Verse(5-12) -> Chorus(13-20) -> SoloGap(21-24) -> Chorus(25-32)", "low_to_high", "dev_original_pilot"),
        ("ORIG-03", "Original Acoustic Folk Ballad", "acoustic_ballad", "A:min", 88, "4/4", 32, "Intro(1-4) -> Verse(5-12) -> Lift(13-20) -> Drop(21-24) -> Finale(25-32)", "low_to_mid", "dev_original_pilot"),
        ("ORIG-04", "Original Funk-Syncopated Groove", "funk_pop", "G:min", 112, "4/4", 32, "GrooveA(1-8) -> Break(9-12) -> GrooveB(13-20) -> AnswerGap(21-22) -> Chorus(23-32)", "mid_syncopated", "dev_original_pilot"),
        ("ORIG-05", "Original Fast Melodic Indie", "indie_rock", "C:maj", 142, "4/4", 32, "Intro(1-4) -> Verse(5-12) -> Chorus(13-20) -> Bridge(21-24) -> Chorus(25-32)", "mid_to_high", "dev_original_pilot"),
        ("ORIG-06", "Original Sparse Piano Theme", "piano_ballad", "F:maj", 96, "4/4", 32, "QuietVerse(1-8) -> Build(9-16) -> AnthemChorus(17-24) -> SoftOutro(25-32)", "high_dynamic_range", "dev_original_pilot"),
        ("ORIG-07", "Original Driving Electro-Hook", "electro_pop", "B:min", 132, "4/4", 32, "Hook(1-8) -> Verse(9-16) -> PreDrop(17-20) -> HeavyChorus(21-28) -> Tag(29-32)", "high_drive", "dev_original_pilot"),
        ("ORIG-08", "Original Mid-Tempo Modal Motif", "modal_folk", "D:dor", 104, "4/4", 32, "MotifA(1-8) -> Variation(9-16) -> SoloGap(17-20) -> FullBand(21-28) -> Cadence(29-32)", "mid_to_high", "dev_original_pilot"),
        ("ORIG-09", "Original Bright Major Hook", "power_pop", "G:maj", 128, "4/4", 32, "Verse(1-8) -> Chorus(9-16) -> Verse(17-24) -> FinalChorus(25-32)", "mid_to_high", "dev_original_pilot"),
        ("ORIG-10", "Original Half-Time Dramatic Build", "cinematic_pop", "C:min", 140, "4/4_halftime_feel", 32, "HalfTimeVerse(1-8) -> PreChorus(9-16) -> FullChorus(17-24) -> Breakdown(25-32)", "low_to_high", "dev_original_pilot"),
        ("ORIG-11", "Original Dense Vocal Counterpoint", "alt_pop", "A:maj", 116, "4/4", 32, "BusyLeadVerse(1-8) -> OpenChorus(9-16) -> BusyVerse(17-24) -> OpenOutro(25-32)", "busy_lead_test", "dev_original_pilot"),
        ("ORIG-12", "Original Short-Gap Call & Response", "blues_rock", "E:min", 108, "4/4", 32, "CallVerse(1-8) -> Gap2Bar(9-10) -> Response(11-16) -> Chorus(17-24) -> Tag(25-32)", "short_answer_test", "dev_original_pilot"),
        ("ORIG-13", "Original Narrow-Band Steady Pulse", "synth_wave", "F#:min", 122, "4/4", 32, "SteadyA(1-8) -> LiftB(9-16) -> SteadyA(17-24) -> ClimaxB(25-32)", "narrow_band_contrast", "heldout_eval_pilot"),
        ("ORIG-14", "Original Classical-Style Minor Theme (PD/Orig)", "neoclassical", "D:min", 136, "4/4", 32, "ThemeA(1-8) -> ThemeB(9-16) -> SoloGap(17-20) -> ThemeAFull(21-28) -> Coda(29-32)", "high_drive", "heldout_eval_pilot"),
        ("ORIG-15", "Original Slow Heavy Stomp", "dark_pop", "C#:min", 92, "4/4", 32, "SparseIntro(1-4) -> StompVerse(5-12) -> HeavyChorus(13-20) -> Drop(21-24) -> Chorus(25-32)", "low_to_high", "heldout_eval_pilot"),
        ("ORIG-16", "Original Upbeat Syncopated Finale", "dance_pop", "A:min", 130, "4/4_halftime_bridge", 32, "Verse(1-8) -> Chorus(9-16) -> HalfTimeBridge(17-24) -> FinalChorus(25-32)", "mid_to_high", "heldout_eval_pilot"),
    ]

    fieldnames = [
        "composition_id",
        "working_title",
        "source_style",
        "target_key",
        "target_bpm",
        "meter_feel",
        "bars",
        "section_map",
        "contrast_focus",
        "pilot_split",
        "license_clearance",
        "render_chain_fixed",
        "loudness_target_lufs",
        "true_peak_ceiling_dbtp",
        "candidates_compared",
        "is_calibration_item",
        "is_hidden_repeat_check",
        # Strictly EMPTY human annotation columns (never fabricated!)
        "rater_id",
        "blind_order_shown",
        "pref_rank_1st_label",
        "pref_rank_2nd_label",
        "pref_rank_3rd_label",
        "score_A_identity_1to5",
        "score_A_riff_cohesion_1to5",
        "score_A_section_contrast_1to5",
        "score_A_band_lock_1to5",
        "score_A_metal_idiom_1to5",
        "score_B_identity_1to5",
        "score_B_riff_cohesion_1to5",
        "score_B_section_contrast_1to5",
        "score_B_band_lock_1to5",
        "score_B_metal_idiom_1to5",
        "score_C_identity_1to5",
        "score_C_riff_cohesion_1to5",
        "score_C_section_contrast_1to5",
        "score_C_band_lock_1to5",
        "score_C_metal_idiom_1to5",
        "freeform_musical_note",
    ]

    out_csv = OUT / "preference_template.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for idx, (cid, title, style, key, bpm, meter, bars, sec_map, focus, psplit) in enumerate(specs, start=1):
            row = {
                "composition_id": cid,
                "working_title": title,
                "source_style": style,
                "target_key": key,
                "target_bpm": bpm,
                "meter_feel": meter,
                "bars": bars,
                "section_map": sec_map,
                "contrast_focus": focus,
                "pilot_split": psplit,
                "license_clearance": "CC_BY_4.0_original_or_PD_required",
                "render_chain_fixed": "MetalGTX_sforzando_fixed_mix_same_MIDI_tempo_lead",
                "loudness_target_lufs": "-14.0",
                "true_peak_ceiling_dbtp": "-1.0",
                "candidates_compared": "A(V2b_ModeE) | B(V2b_indep_ranker) | C(V2b_joint8_ranker)",
                "is_calibration_item": "True" if idx <= 3 else "False",
                "is_hidden_repeat_check": "True" if idx in (5, 11) else "False",
            }
            for col in fieldnames:
                row.setdefault(col, "")
            w.writerow(row)
    return {
        "n_compositions": len(specs),
        "n_dev_pilot": sum(1 for s in specs if s[-1] == "dev_original_pilot"),
        "n_heldout_pilot": sum(1 for s in specs if s[-1] == "heldout_eval_pilot"),
        "human_scores_filled": 0,
        "csv_path": str(out_csv),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p15 = audit_prior_15_pairs()
    meta = audit_lakh_msd_shs_metadata_pathway()
    tmpl = write_preference_template()

    out_json = OUT / "metadata_matching_audit.json"
    out_json.write_text(
        json.dumps({"paired_15_audit": p15, "lakh_msd_shs_metadata_pathway": meta, "preference_template": tmpl}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[Paired 15 audit]:", json.dumps(p15, indent=2), flush=True)
    print("[Lakh/MSD/SHS local counts]:", json.dumps(meta["local_linkable_counts"], indent=2), flush=True)
    print("[Preference template]:", json.dumps(tmpl, indent=2), flush=True)
    print(f"[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
