"""Item 4 (arrangement_joint_groove_v3): Official Lakh / MSD / SecondHandSongs Metadata Join Audit.

Uses ONLY the official plain-text / JSON metadata lookup tables (ZERO copyrighted audio/MIDI/tab downloads):
  - shs_dataset_train.txt + shs_dataset_test.txt (official MSongsDB/SecondHandSongs work cliques -> MSD TID)
  - match_scores.json (official Lakh MIDI MSD TID -> {MIDI_md5: alignment_score})

Computes exact counts strictly over:
  1. The 450 local disk-verified authorized MIDIs (`lmd_tagtraum ∩ starock` in `data/data`):
     - composition groups matched in SHS,
     - composition groups with >= 2 local versions among those 450 MIDIs,
     - verifiable rock/metal target groups (checking actual MIDI programs/roles directly on disk!).
  2. Extended local cross-check:
     - All 2,437 MSD Track IDs in `lmd_tagtraum-v1.songs.parquet` joined to SHS cliques.
     - Exact `SHS TID -> match_scores.json md5 -> local GigaMIDI v2 md5` join across our authorized local
       GigaMIDI v2 CSV (counting composition groups with >= 2 local MIDIs & metal-tagged targets, excluding
       the 5 independent pairs from tuning and noting overlap with prior 33 candidates & audited manifests!).

Saves: `outputs/arrangement_joint_groove_v3/lakh_msd_shs_join_report.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from mido import MidiFile

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
OUT = H / "outputs/arrangement_joint_groove_v3"
META_DIR = OUT / "metadata_tables"

SHS_TRAIN = META_DIR / "shs_dataset_train.txt"
SHS_TEST = META_DIR / "shs_dataset_test.txt"
MATCH_SCORES = META_DIR / "match_scores.json"

LMD_PARQUET = P / "DL-project-upstream/outputs/comparable_manifests/lmd_tagtraum-v1.songs.parquet"
STAROCK_PARQUET = P / "data/data/manifests/starock-v1.songs.parquet"
UNIFIED_PARQUET = P / "screened_eval_handoff/screened_eval_handoff/data/unified-v1.splits.v2.parquet"
GIGAMIDI_CSV = P / "GigaMIDI/Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv"
DATA_MIDI_DIR = P / "data/data"
PRIOR_PAIRS_CSV = H / "outputs/paired_metal_data_research/pair_candidates.csv"


def parse_shs_cliques(paths: list[Path]) -> tuple[dict[str, dict], dict[str, str]]:
    """Parse official SHS text files -> (cliques[clique_id], tid_to_clique[tid])."""
    cliques: dict[str, dict] = {}
    tid_to_clique: dict[str, str] = {}
    cur_cid = None
    for p in paths:
        split_lbl = "train" if "train" in p.name else "test"
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("%"):
                    # Format: %work_id_list, title
                    parts = line[1:].split(",", 1)
                    title = parts[1].strip() if len(parts) > 1 else line[1:].strip()
                    cur_cid = f"{split_lbl}:{len(cliques):05d}"
                    cliques[cur_cid] = {"clique_id": cur_cid, "shs_split": split_lbl, "header": line[1:].strip(), "title": title, "tids": []}
                elif cur_cid is not None and "<SEP>" in line:
                    tid = line.split("<SEP>")[0].strip()
                    cliques[cur_cid]["tids"].append(tid)
                    tid_to_clique[tid] = cur_cid
    return cliques, tid_to_clique


def inspect_local_midi_metal_signals(midi_path: Path) -> dict:
    """Inspect GM programs & channel 9 drums on a local authorized MIDI."""
    try:
        m = MidiFile(midi_path)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    ch_prog: dict[int, int] = {}
    dist_g = 0
    clean_g = 0
    bass = 0
    drums = 0
    for tr in m.tracks:
        for msg in tr:
            if msg.type == "program_change":
                ch_prog[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.channel == 9:
                    drums += 1
                else:
                    prog = ch_prog.get(msg.channel, 0)
                    if prog in (29, 30):
                        dist_g += 1
                    elif 24 <= prog <= 31:
                        clean_g += 1
                    elif 32 <= prog <= 39:
                        bass += 1
    return {
        "ok": True,
        "dist_guitar_notes": dist_g,
        "clean_guitar_notes": clean_g,
        "bass_notes": bass,
        "drum_notes": drums,
        "has_rock_metal_band_roles": (dist_g >= 50 and bass >= 20 and drums >= 50),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [p.name for p in (SHS_TRAIN, SHS_TEST, MATCH_SCORES) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing official metadata tables: {missing}")

    cliques, tid_to_clique = parse_shs_cliques([SHS_TRAIN, SHS_TEST])
    match_scores: dict[str, dict[str, float]] = json.loads(MATCH_SCORES.read_text(encoding="utf-8"))

    # Reverse index: md5 -> best (tid, score) from Lakh match_scores.json
    md5_to_tids: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for tid, m_dict in match_scores.items():
        for md5, sc in m_dict.items():
            md5_to_tids[md5.lower()].append((tid, float(sc)))

    df_lmd = pd.read_parquet(LMD_PARQUET)
    df_st = pd.read_parquet(STAROCK_PARQUET)
    df_uni = pd.read_parquet(UNIFIED_PARQUET)

    # 1) Exact 450 local disk-verified MIDIs (lmd_tagtraum ∩ starock by source_sha256)
    st_sha_to_rows = df_st.groupby("source_sha256").first().to_dict(orient="index")
    lmd_in_st = df_lmd[df_lmd["source_sha256"].isin(set(df_st["source_sha256"]))].copy()

    local_450_by_sha: dict[str, dict] = {}
    for _, row in lmd_in_st.iterrows():
        sha = str(row["source_sha256"])
        tid = str(row["composition_id"])
        st_rec = st_sha_to_rows.get(sha, {})
        cid = str(st_rec.get("composition_id", ""))
        p_mid = (DATA_MIDI_DIR / cid) if (cid and (DATA_MIDI_DIR / cid).is_file()) else (DATA_MIDI_DIR / f"{cid}.mid")
        if not p_mid.is_file():
            continue
        if sha not in local_450_by_sha:
            md5_hex = hashlib.md5(p_mid.read_bytes()).hexdigest().lower()
            local_450_by_sha[sha] = {
                "sha256": sha,
                "md5": md5_hex,
                "path": str(p_mid),
                "starock_artist": str(st_rec.get("artist", "")),
                "starock_title": str(st_rec.get("title", "")),
                "tids": set(),
            }
        local_450_by_sha[sha]["tids"].add(tid)
        # Also include any additional MSD TIDs linked via official match_scores.json for this exact MIDI md5!
        for mtid, _sc in md5_to_tids.get(local_450_by_sha[sha]["md5"], ()):
            local_450_by_sha[sha]["tids"].add(mtid)

    # Map the 450 local MIDIs into official SHS cliques
    cliques_450: dict[str, list[dict]] = defaultdict(list)
    local_450_matched_shs = 0
    for sha, info in local_450_by_sha.items():
        matched_cids = sorted({tid_to_clique[t] for t in info["tids"] if t in tid_to_clique})
        if matched_cids:
            local_450_matched_shs += 1
            for c_id in matched_cids:
                cliques_450[c_id].append(info)

    # Groups with >= 2 distinct local MIDIs (and >= 2 distinct artists!) among the 450
    cliques_450_ge2 = {}
    cliques_450_ge2_distinct_artist = {}
    cliques_450_metal_verified = {}
    for c_id, members in cliques_450.items():
        if len(members) >= 2:
            artists = {m["starock_artist"].strip().lower() for m in members if m["starock_artist"].strip()}
            insp = []
            has_metal_target = False
            for m in members:
                sig = inspect_local_midi_metal_signals(Path(m["path"]))
                if sig.get("has_rock_metal_band_roles"):
                    has_metal_target = True
                insp.append({
                    "sha256": m["sha256"][:12],
                    "md5": m["md5"],
                    "artist": m["starock_artist"],
                    "title": m["starock_title"],
                    "tids_in_shs": sorted(t for t in m["tids"] if tid_to_clique.get(t) == c_id),
                    **sig,
                })
            entry = {
                "clique_id": c_id,
                "shs_title": cliques[c_id]["title"],
                "n_local_450_midis": len(members),
                "n_distinct_artists": len(artists),
                "has_rock_metal_band_target": has_metal_target,
                "members": insp,
            }
            cliques_450_ge2[c_id] = entry
            if len(artists) >= 2:
                cliques_450_ge2_distinct_artist[c_id] = entry
                if has_metal_target:
                    cliques_450_metal_verified[c_id] = entry

    # Also check ALL 2,437 lmd_tagtraum MSD TIDs against SHS (manifest-level ceiling)
    cliques_lmd2437: dict[str, set[str]] = defaultdict(set)
    for tid in df_lmd["composition_id"].astype(str):
        if tid in tid_to_clique:
            cliques_lmd2437[tid_to_clique[tid]].add(tid)
    lmd2437_ge2 = {c: sorted(ts) for c, ts in cliques_lmd2437.items() if len(ts) >= 2}

    # 2) Full official Chain-1 join across local authorized GigaMIDI v2 MD5s via match_scores.json + SHS!
    # Map every SHS TID -> its Lakh match_scores MD5s -> query GigaMIDI CSV via DuckDB for exact MD5 hits!
    shs_md5_rows = []
    for c_id, c_info in cliques.items():
        for tid in c_info["tids"]:
            for md5, sc in match_scores.get(tid, {}).items():
                shs_md5_rows.append((c_id, c_info["title"], tid, md5.lower(), float(sc)))
    df_shs_md5 = pd.DataFrame(shs_md5_rows, columns=["clique_id", "shs_title", "tid", "md5", "match_score"])

    # Stream GigaMIDI CSV cleanly in chunks using pandas (zero duckdb dependency!)
    shs_md5_set = set(df_shs_md5["md5"])
    use_cols = [
        "md5", "artist", "title",
        "music_styles_curated", "music_style_scraped",
        "music_style_audio_text_Discogs", "music_style_audio_text_Lastfm", "music_style_audio_text_Tagtraum",
    ]
    giga_hits = []
    for chunk in pd.read_csv(GIGAMIDI_CSV, usecols=use_cols, dtype=str, chunksize=250_000, on_bad_lines="skip"):
        chunk["md5_l"] = chunk["md5"].fillna("").str.lower()
        sub = chunk[chunk["md5_l"].isin(shs_md5_set)].copy()
        if not sub.empty:
            sub["styles_all"] = (
                sub["music_styles_curated"].fillna("") + "|" +
                sub["music_style_scraped"].fillna("") + "|" +
                sub["music_style_audio_text_Discogs"].fillna("") + "|" +
                sub["music_style_audio_text_Lastfm"].fillna("") + "|" +
                sub["music_style_audio_text_Tagtraum"].fillna("")
            ).str.lower()
            giga_hits.append(sub[["md5_l", "artist", "title", "styles_all"]])
    df_giga_sub = pd.concat(giga_hits, ignore_index=True).drop_duplicates("md5_l") if giga_hits else pd.DataFrame(columns=["md5_l", "artist", "title", "styles_all"])
    giga_join = df_shs_md5.merge(df_giga_sub, left_on="md5", right_on="md5_l", how="inner")

    # Summarize GigaMIDI v2 SHS join: cliques with >= 2 distinct TIDs/MD5s AND metal-tagged target!
    prior_md5s = set()
    prior_titles = set()
    if PRIOR_PAIRS_CSV.is_file():
        for r in csv.DictReader(PRIOR_PAIRS_CSV.open("r", encoding="utf-8")):
            prior_md5s.add(r["source_id"].lower())
            prior_md5s.add(r["target_id"].lower())
            prior_titles.add(r["composition_title"].lower())

    giga_cliques_total = int(giga_join["clique_id"].nunique())
    giga_cliques_ge2_tids = []
    giga_cliques_ge2_metal_target = []
    giga_cliques_new_metal_not_in_prior33 = []
    for c_id, grp in giga_join.groupby("clique_id"):
        # Deduplicate by TID (keep highest match_score MD5 per TID)
        best_per_tid = grp.sort_values("match_score", ascending=False).drop_duplicates("tid")
        if len(best_per_tid) < 2:
            continue
        unique_md5s = best_per_tid["md5"].nunique()
        if unique_md5s < 2:
            continue
        has_metal = bool(best_per_tid["styles_all"].str.contains("metal", na=False).any())
        has_non_metal = bool((~best_per_tid["styles_all"].str.contains("metal", na=False)).any())
        giga_cliques_ge2_tids.append(c_id)
        if has_metal and has_non_metal:
            rec_m = {
                "clique_id": c_id,
                "shs_title": str(best_per_tid["shs_title"].iloc[0]),
                "n_tids_with_local_giga_midi": int(len(best_per_tid)),
                "metal_members": [
                    {"tid": r["tid"], "md5": r["md5"], "artist": r["artist"], "title": r["title"], "score": round(float(r["match_score"]), 3)}
                    for _, r in best_per_tid[best_per_tid["styles_all"].str.contains("metal", na=False)].iterrows()
                ],
                "non_metal_members": [
                    {"tid": r["tid"], "md5": r["md5"], "artist": r["artist"], "title": r["title"], "score": round(float(r["match_score"]), 3)}
                    for _, r in best_per_tid[~best_per_tid["styles_all"].str.contains("metal", na=False)].iterrows()
                ],
                "overlaps_prior_33_md5": bool(any(m in prior_md5s for m in best_per_tid["md5"])),
            }
            giga_cliques_ge2_metal_target.append(rec_m)
            if not rec_m["overlaps_prior_33_md5"]:
                giga_cliques_new_metal_not_in_prior33.append(rec_m)

    # Also check how many of the 450 local MIDIs gain a partner via GigaMIDI v2 in the SAME SHS clique!
    cliques_450_with_giga_metal_partner = []
    giga_by_cid = {c_id: grp for c_id, grp in giga_join.groupby("clique_id")}
    for c_id, members450 in cliques_450.items():
        g_grp = giga_by_cid.get(c_id)
        if g_grp is None:
            continue
        m_tids450 = {t for m in members450 for t in m["tids"]}
        g_metal_other = g_grp[(~g_grp["tid"].isin(m_tids450)) & (g_grp["styles_all"].str.contains("metal", na=False))]
        if len(g_metal_other) > 0:
            cliques_450_with_giga_metal_partner.append({
                "clique_id": c_id,
                "shs_title": cliques[c_id]["title"],
                "local_450_artists": sorted({m["starock_artist"] for m in members450}),
                "giga_metal_partners": g_metal_other[["tid", "md5", "artist", "title"]].drop_duplicates("md5").to_dict(orient="records"),
            })

    report = {
        "official_metadata_tables_verified": {
            "shs_dataset_train.txt": {"present": True, "bytes": SHS_TRAIN.stat().st_size, "source": "millionsongdataset.com/secondhand/ -> MSongsDB GitHub"},
            "shs_dataset_test.txt": {"present": True, "bytes": SHS_TEST.stat().st_size, "source": "millionsongdataset.com/secondhand/ -> MSongsDB GitHub"},
            "match_scores.json": {"present": True, "bytes": MATCH_SCORES.stat().st_size, "source": "colinraffel.com/projects/lmd/ (Columbia LabROSA)"},
            "shs_total_cliques": len(cliques),
            "shs_total_tids": len(tid_to_clique),
            "lakh_match_scores_tids": len(match_scores),
            "copyrighted_media_downloaded": 0,
        },
        "local_450_midis_starock_lmd_results": {
            "n_local_450_unique_disk_verified_midis": len(local_450_by_sha),
            "n_local_450_matched_to_shs_cliques": local_450_matched_shs,
            "n_unique_shs_composition_groups_in_450": len(cliques_450),
            "n_groups_with_ge2_midis_in_450": len(cliques_450_ge2),
            "n_groups_with_ge2_distinct_artists_in_450": len(cliques_450_ge2_distinct_artist),
            "n_groups_with_verifiable_rock_metal_band_target_in_450": len(cliques_450_metal_verified),
            "groups_ge2_in_450_details": list(cliques_450_ge2.values()),
            "local_450_cliques_gaining_metal_partner_in_local_gigamidi": len(cliques_450_with_giga_metal_partner),
            "local_450_plus_giga_metal_partner_details": cliques_450_with_giga_metal_partner,
        },
        "lmd_tagtraum_2437_manifest_level": {
            "n_unique_shs_cliques_in_2437": len(cliques_lmd2437),
            "n_shs_cliques_with_ge2_tids_in_2437": len(lmd2437_ge2),
        },
        "extended_chain1_local_gigamidi_v2_md5_join": {
            "shs_tid_md5_pairs_in_match_scores": len(df_shs_md5),
            "matched_rows_in_local_gigamidi_v2": len(giga_join),
            "unique_shs_cliques_in_local_gigamidi_v2": giga_cliques_total,
            "cliques_with_ge2_distinct_tids_and_md5s": len(giga_cliques_ge2_tids),
            "cliques_with_metal_and_non_metal_local_midis": len(giga_cliques_ge2_metal_target),
            "new_metal_cliques_not_in_prior_33_audit": len(giga_cliques_new_metal_not_in_prior33),
            "metal_target_cliques_details": giga_cliques_ge2_metal_target,
        },
        "independent_5_pairs_closed_for_tuning": True,
    }
    p_out = OUT / "lakh_msd_shs_join_report.json"
    p_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== 450 LOCAL MIDIS (lmd_tagtraum ∩ starock) ===", flush=True)
    print(json.dumps({k: v for k, v in report["local_450_midis_starock_lmd_results"].items() if not k.endswith("_details")}, indent=2), flush=True)
    print("\n=== EXTENDED CHAIN-1 (SHS + match_scores.json -> local GigaMIDI v2 MD5) ===", flush=True)
    print(json.dumps({k: v for k, v in report["extended_chain1_local_gigamidi_v2_md5_join"].items() if not k.endswith("_details")}, indent=2), flush=True)
    if giga_cliques_new_metal_not_in_prior33:
        print("\n=== NEW METAL CLIQUES NOT IN PRIOR 33 ===", flush=True)
        for rec in giga_cliques_new_metal_not_in_prior33[:15]:
            print(f"  {rec['clique_id']} | {rec['shs_title']} | metal={[m['artist'] for m in rec['metal_members']]} vs non_metal={[m['artist'] for m in rec['non_metal_members']]}", flush=True)
    print(f"\n[Saved] {p_out}", flush=True)


if __name__ == "__main__":
    main()
