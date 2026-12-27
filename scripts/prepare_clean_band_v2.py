"""Build a leakage-audited clean band_planner dataset excluding all v2 reserved groups and alternates.

Source corpus: existing GigaMIDI labeled_v3 windows (same extraction pipeline as band_planner).
Exclusion rules (applied against full unified-v1.splits.v2.parquet reserved partitions, not just the 70 screened groups):
  R1_reserved_v2_split:          v2 split in {motif_eval, cover_eval_target, cover_eval_non_target, excluded_overlap, motif_dev}
                                 or non-empty reserved_role or group_key_v2 in reserved / screened-70 / calibration groups.
  R2_exact_hash_or_comp_key:     md5, sha256, or composition_key matches any reserved manifest row.
  R3_canonical_artist_title:     canonical (artist, title) matches (or same-artist title substring >=5 chars) any reserved row.
  R4_cross_artist_cover_title:   canonical title (>=5 chars) matches any reserved row (catches covers/artist aliases).
  R5_melodic_fingerprint:        non-trivial 11-interval lead shingle overlaps any readable reserved MIDI pitched track.
  R6_unmatched_in_manifest:      file cannot be matched to unified-v1.songs.parquet (conservatively excluded).
  R7_propagated_alternate:       shares group_key_v2, composition_key, or canonical (artist, title) with an R1-R5 file.

Clean train/val/test split:
  Connected components over (group_key_v2, canonical_artist, canonical_title, non-trivial lead shingles) are hashed
  deterministically with a fixed seed into train (82%) / val (10%) / test (8%). Drumless metal windows that fall into
  val/test components are dropped (never moved to train) to preserve zero artist/group overlap and full drum targets in val/test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from songgen.cover.band_plan import STYLES, monophonic
from songgen.cover.pilot_data import read_parts

DATA_VERSION = "clean-band-v2-from-labeled-v3"
RESERVED_SPLITS = {"motif_eval", "cover_eval_target", "cover_eval_non_target", "excluded_overlap", "motif_dev"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def canon_artist(artist: str | None) -> str:
    text = str(artist or "").lower().strip()
    text = re.sub(r"\(the\)$|,\s*the$|^the\s+", "", text).strip()
    if "," in text:
        parts = [p.strip() for p in text.split(",", 1)]
        text = f"{parts[1]} {parts[0]}"
    return norm(text)


def canon_title(title: str | None) -> str:
    text = str(title or "").lower().strip()
    text = re.sub(
        r"\(\d+\)|\.\d+$|\bv\d+\b|\bkaraoke\b|\bxg\b|\bgm\b|\blive\b|\bremix\b|\bversion\b|\bver\b|\bacoustic\b",
        "",
        text,
    )
    return norm(text)


def nontrivial_shingles(notes) -> set[tuple[tuple[int, int], ...]]:
    """Transposition-invariant 11-interval shingles with >=3 distinct intervals and >=5 pitch moves."""
    ivs = [(p2 - p1, t2 - t1) for (t1, p1, _), (t2, p2, _) in zip(notes, notes[1:])]
    out = set()
    for i in range(max(0, len(ivs) - 10)):
        sh = tuple(ivs[i : i + 11])
        if len({d for d, _ in sh}) >= 3 and sum(d != 0 for d, _ in sh) >= 5:
            out.add(sh)
    return out


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        while self.parent.setdefault(x, x) != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_reserved_fingerprints(project_root: Path, handoff_root: Path, res_df: pd.DataFrame):
    midi_bytes: dict[str, bytes] = {}
    source_used: dict[str, str] = {}

    # 1. Local starock files
    for r in res_df[res_df.dataset_source == "starock_local"].to_dict("records"):
        fp = project_root / "data" / str(r["local_path"]).replace("\\", "/")
        if fp.is_file():
            midi_bytes[r["composition_id"]] = fp.read_bytes()
            source_used[r["composition_id"]] = "starock_local"

    # 2. Screened 70 + calibration MIDIs
    man70 = pd.read_csv(handoff_root / "run_manifest.csv")
    for r in man70.to_dict("records"):
        fp = handoff_root / r["midi_file"]
        if fp.is_file():
            midi_bytes[r["composition_id"]] = fp.read_bytes()
            source_used[r["composition_id"]] = "screened_handoff_midi"
    cal = pd.read_csv(handoff_root / "calibration" / "calibration_manifest.csv")
    for r in cal.to_dict("records"):
        fp = handoff_root / "calibration" / r["midi_file"]
        if fp.is_file():
            midi_bytes[r["composition_id"]] = fp.read_bytes()
            source_used[r["composition_id"]] = "calibration_midi"

    # 3. GigaMIDI parquet archives for remaining reserved gigamidi rows
    missing_giga = res_df[(res_df.dataset_source == "gigamidi") & (~res_df.composition_id.isin(midi_bytes))]
    need_md5 = set(missing_giga.source_md5.dropna().str.lower())
    md5_to_cids: dict[str, list[str]] = defaultdict(list)
    for r in missing_giga.to_dict("records"):
        md5_to_cids[str(r["source_md5"]).lower()].append(r["composition_id"])

    parquet_paths = (
        sorted((project_root / "GigaMIDI" / "v2.0.0").glob("*/*.parquet"))
        + sorted((project_root / "GigaMIDI" / "v1.0.0").glob("*.parquet"))
        + sorted((project_root / "GigaMIDI" / "no-drums").glob("*.parquet"))
    )
    for pq_path in parquet_paths:
        if not need_md5:
            break
        schema_names = pq.read_schema(pq_path).names
        if "md5" not in schema_names or "music" not in schema_names:
            continue
        tbl = pq.read_table(pq_path, columns=["md5", "music"])
        md5s = tbl["md5"].to_pylist()
        for idx, val in enumerate(md5s):
            xl = str(val).lower()
            if xl in need_md5:
                raw = tbl["music"][idx].as_py()
                for cid in md5_to_cids[xl]:
                    midi_bytes[cid] = raw
                    source_used[cid] = pq_path.relative_to(project_root).as_posix()
                need_md5.discard(xl)

    shingle_to_cids: dict[tuple, set[str]] = defaultdict(set)
    parsed_ok, parse_skipped = 0, []
    for cid, raw in midi_bytes.items():
        try:
            parts = read_parts(raw)
        except Exception as exc:
            parse_skipped.append({"composition_id": cid, "reason": f"parse_error:{type(exc).__name__}"})
            continue
        if not parts:
            parse_skipped.append({"composition_id": cid, "reason": "non_4_4_or_empty"})
            continue
        parsed_ok += 1
        for key, notes in parts.items():
            if key[1] == 9:
                continue
            for sh in nontrivial_shingles(monophonic(notes)):
                shingle_to_cids[sh].add(cid)

    unread = sorted(set(res_df.composition_id) - set(midi_bytes))
    coverage = {
        "reserved_manifest_rows": int(len(res_df)),
        "reserved_midis_located": len(midi_bytes),
        "reserved_midis_not_located": len(unread),
        "reserved_midis_not_located_ids": unread,
        "reserved_midis_parsed_4_4": parsed_ok,
        "reserved_midis_parse_skipped_count": len(parse_skipped),
        "reserved_midis_parse_skipped_sample": parse_skipped[:20],
        "unique_nontrivial_shingles": len(shingle_to_cids),
    }
    return shingle_to_cids, coverage


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project"))
    ap.add_argument("--source-corpus", type=Path,
                    default=Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-main\DL-project-main\outputs\gigamidi_band\labeled_v3"))
    ap.add_argument("--out", type=Path,
                    default=Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\clean_band_v2\dataset"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    P = args.project_root.resolve()
    handoff = P / "screened_eval_handoff" / "screened_eval_handoff"
    splits_path = handoff / "data" / "unified-v1.splits.v2.parquet"
    songs_path = handoff / "data" / "unified-v1.songs.parquet"
    man70_path = handoff / "run_manifest.csv"
    cal_path = handoff / "calibration" / "calibration_manifest.csv"
    npz_path = args.source_corpus / "band_data.npz"
    win_path = args.source_corpus / "windows.json"

    splits = pd.read_parquet(splits_path)
    songs = pd.read_parquet(songs_path)
    m = splits.merge(
        songs[["composition_id", "dataset_source", "source_md5", "computed_md5", "title", "duplicate_group", "local_path"]],
        on="composition_id",
        how="left",
    )
    m["ca"] = m["artist"].map(canon_artist)
    m["ct"] = m["title"].map(canon_title)
    m["cck"] = m["ca"] + "|" + m["ct"]

    man70 = pd.read_csv(man70_path)
    cal = pd.read_csv(cal_path)
    res_mask = (
        m["split"].isin(RESERVED_SPLITS)
        | (m["reserved_role"].fillna("").astype(str).str.strip() != "")
        | m["group_key_v2"].isin(set(man70["group_key_v2"]))
        | m["composition_id"].isin(set(cal["composition_id"]))
    )
    res_g2 = set(m.loc[res_mask, "group_key_v2"].dropna())
    # Expand to every row in any reserved group_key_v2
    res_df = m[m["group_key_v2"].isin(res_g2)].copy()

    res_md5 = set(res_df["source_md5"].dropna().str.lower()) | set(res_df["computed_md5"].dropna().str.lower())
    res_sha = set(res_df["sha256"].dropna().str.lower())
    res_ck = set(res_df["composition_key"].dropna()) - {""}
    res_cck = {x for x in res_df["cck"] if x.split("|")[0] and x.split("|")[1]}
    res_titles_by_artist = res_df.groupby("ca")["ct"].apply(set).to_dict()
    res_all_titles = {t for t in res_df["ct"] if len(t) >= 5}

    print(f"Reserved v2 groups: {len(res_g2)}, manifest rows: {len(res_df)}", flush=True)
    shingle_to_cids, fp_coverage = load_reserved_fingerprints(P, handoff, res_df)
    print(f"Reserved MIDI fingerprint coverage: {fp_coverage['reserved_midis_located']}/{fp_coverage['reserved_manifest_rows']} "
          f"(parsed 4/4: {fp_coverage['reserved_midis_parsed_4_4']}, shingles: {fp_coverage['unique_nontrivial_shingles']})",
          flush=True)

    # Index manifest by md5 (source_md5 & computed_md5)
    md5_rows: dict[str, list[dict]] = defaultdict(list)
    for col in ("source_md5", "computed_md5"):
        sub = m.dropna(subset=[col])
        for row in sub.to_dict("records"):
            md5_rows[str(row[col]).lower()].append(row)

    windows = json.loads(win_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as arr:
        x_all = arr["x"]
        chord_all = arr["chord"]
        groove_all = arr["groove"]
        style_all = arr["style"]
        if len(windows) != len(x_all):
            raise ValueError("Source windows.json and band_data.npz length mismatch")

    by_md5_indices: dict[str, list[int]] = defaultdict(list)
    for idx, w in enumerate(windows):
        by_md5_indices[w["md5"].lower()].append(idx)

    # Audit every unique source file in labeled_v3
    file_records: dict[str, dict] = {}
    excluded_reasons: dict[str, list[str]] = defaultdict(list)
    fp_match_details: dict[str, list[str]] = {}
    unmatched_md5s: list[str] = []

    for md5_hex, w_indices in sorted(by_md5_indices.items()):
        w0 = windows[w_indices[0]]
        matched = md5_rows.get(md5_hex, [])
        if not matched:
            unmatched_md5s.append(md5_hex)
            excluded_reasons[md5_hex].append("R6_unmatched_in_manifest")
            file_records[md5_hex] = {
                "md5": md5_hex, "sha256": "", "composition_id": "", "group_key_v2": "",
                "v2_split": "UNMATCHED", "artist": w0.get("artist_group", ""), "title": "",
                "canonical_artist": canon_artist(w0.get("artist_group", "")), "canonical_title": "",
                "composition_key": "", "style": w0["style"], "drums_observed": bool(w0["drums_observed"]),
                "n_windows": len(w_indices),
            }
            continue

        # Aggregate all manifest rows tied to this md5
        g2s = sorted({r["group_key_v2"] for r in matched})
        v2_splits = sorted({r["split"] for r in matched})
        cids = sorted({r["composition_id"] for r in matched})
        shas = sorted({str(r["sha256"]).lower() for r in matched if pd.notna(r["sha256"])})
        cks = sorted({str(r["composition_key"]) for r in matched if pd.notna(r["composition_key"]) and r["composition_key"]})
        cas = sorted({r["ca"] for r in matched if r["ca"]})
        cts = sorted({r["ct"] for r in matched if r["ct"]})
        ccks = sorted({r["cck"] for r in matched if r["cck"].split("|")[0] and r["cck"].split("|")[1]})
        primary = matched[0]
        file_records[md5_hex] = {
            "md5": md5_hex, "sha256": "|".join(shas), "composition_id": "|".join(cids),
            "group_key_v2": g2s[0] if len(g2s) == 1 else "|".join(g2s),
            "all_g2": g2s, "v2_split": v2_splits[0] if len(v2_splits) == 1 else "|".join(v2_splits),
            "artist": str(primary["artist"]), "title": str(primary["title"]),
            "canonical_artist": cas[0] if cas else canon_artist(w0.get("artist_group", "")),
            "canonical_title": cts[0] if cts else "", "all_cts": cts, "all_cks": cks, "all_ccks": ccks,
            "composition_key": "|".join(cks), "style": w0["style"], "drums_observed": bool(w0["drums_observed"]),
            "n_windows": len(w_indices),
        }

        # R1: reserved v2 split / group
        if (set(v2_splits) & RESERVED_SPLITS) or (set(g2s) & res_g2):
            excluded_reasons[md5_hex].append("R1_reserved_v2_split")
        # R2: exact md5/sha256/composition_key
        if (md5_hex in res_md5) or (set(shas) & res_sha) or (set(cks) & res_ck):
            excluded_reasons[md5_hex].append("R2_exact_hash_or_comp_key")
        # R3: canonical artist|title or same-artist title substring
        r3_hit = bool(set(ccks) & res_cck)
        if not r3_hit:
            for ca in cas:
                r_titles = res_titles_by_artist.get(ca, set())
                for ct in cts:
                    if ct and any(rt and (ct == rt or (len(ct) >= 5 and len(rt) >= 5 and (ct in rt or rt in ct)))
                                  for rt in r_titles):
                        r3_hit = True
                        break
        if r3_hit:
            excluded_reasons[md5_hex].append("R3_canonical_artist_title")
        # R4: cross-artist cover title (>=5 chars)
        if any(ct in res_all_titles for ct in cts):
            excluded_reasons[md5_hex].append("R4_cross_artist_cover_title")
        # R5: non-trivial lead melodic shingle overlap with reserved MIDIs
        hit_cids = set()
        for idx in w_indices:
            for sh in nontrivial_shingles(windows[idx]["lead"]):
                if sh in shingle_to_cids:
                    hit_cids |= shingle_to_cids[sh]
        if hit_cids:
            excluded_reasons[md5_hex].append("R5_melodic_fingerprint")
            fp_match_details[md5_hex] = sorted(hit_cids)[:5]

    # R7: propagate exclusions to any remaining file sharing group_key_v2, composition_key, or canonical (artist, title)
    bad_g2, bad_ck, bad_cck = set(), set(), set()
    for md5_hex in list(excluded_reasons):
        rec = file_records[md5_hex]
        bad_g2.update(rec.get("all_g2", []))
        bad_ck.update(rec.get("all_cks", []))
        bad_cck.update(rec.get("all_ccks", []))
    for md5_hex, rec in file_records.items():
        if md5_hex in excluded_reasons:
            continue
        if (set(rec.get("all_g2", [])) & bad_g2) or (set(rec.get("all_cks", [])) & bad_ck) or (set(rec.get("all_ccks", [])) & bad_cck):
            excluded_reasons[md5_hex].append("R7_propagated_alternate")

    kept_md5s = sorted(md5_hex for md5_hex in file_records if md5_hex not in excluded_reasons)

    # Build connected components over kept files to prevent ANY group/artist/title/shingle leakage across train/val/test
    uf = UnionFind()
    key_owner: dict[str, str] = {}
    file_shingles: dict[str, set] = {}
    for md5_hex in kept_md5s:
        uf.find(md5_hex)
        rec = file_records[md5_hex]
        link_keys = [f"g2:{g}" for g in rec.get("all_g2", []) if g]
        if rec["canonical_artist"]:
            link_keys.append(f"ca:{rec['canonical_artist']}")
        if len(rec["canonical_title"]) >= 6:
            link_keys.append(f"ct:{rec['canonical_title']}")
        shs = set()
        for idx in by_md5_indices[md5_hex]:
            shs |= nontrivial_shingles(windows[idx]["lead"])
        file_shingles[md5_hex] = shs
        for sh in shs:
            link_keys.append(f"sh:{hash(sh)}")
        for k in link_keys:
            if k in key_owner:
                uf.union(md5_hex, key_owner[k])
            else:
                key_owner[k] = md5_hex

    comp_members: dict[str, list[str]] = defaultdict(list)
    for md5_hex in kept_md5s:
        comp_members[uf.find(md5_hex)].append(md5_hex)

    # Deterministic seeded component split: 0=train (82%), 1=val (10%), 2=test (8%)
    md5_split: dict[str, int] = {}
    for comp_id, members in sorted(comp_members.items()):
        bucket = int.from_bytes(hashlib.sha256(f"{DATA_VERSION}:seed={args.seed}:{comp_id}".encode()).digest()[:4], "big") % 100
        sp = 0 if bucket < 82 else 1 if bucket < 92 else 2
        for md5_hex in members:
            md5_split[md5_hex] = sp

    # Assemble clean windows; drop drumless metal windows if assigned to val/test (never leak their artist into train!)
    kept_indices, new_splits, new_windows = [], [], []
    drumless_dropped_non_train = []
    for md5_hex in kept_md5s:
        sp = md5_split[md5_hex]
        rec = file_records[md5_hex]
        if not rec["drums_observed"] and sp != 0:
            drumless_dropped_non_train.append(md5_hex)
            excluded_reasons[md5_hex].append("R8_drumless_metal_non_train_component")
            continue
        for idx in by_md5_indices[md5_hex]:
            w = dict(windows[idx])
            w["split"] = sp
            w["group_key_v2"] = rec["group_key_v2"]
            w["v2_source_split"] = rec["v2_split"]
            w["canonical_artist"] = rec["canonical_artist"]
            kept_indices.append(idx)
            new_splits.append(sp)
            new_windows.append(w)

    final_kept_md5s = sorted(md5_hex for md5_hex in kept_md5s if md5_hex not in excluded_reasons)

    # Hard zero-leakage verification assertions
    by_sp_sets = {sp: {k: set() for k in ("md5", "sha256", "g2", "ck", "ca", "shingle")} for sp in (0, 1, 2)}
    for md5_hex in final_kept_md5s:
        sp = md5_split[md5_hex]
        rec = file_records[md5_hex]
        by_sp_sets[sp]["md5"].add(md5_hex)
        if rec["sha256"]:
            by_sp_sets[sp]["sha256"].update(rec["sha256"].split("|"))
        by_sp_sets[sp]["g2"].update(rec.get("all_g2", []))
        by_sp_sets[sp]["ck"].update(rec.get("all_cks", []))
        if rec["canonical_artist"]:
            by_sp_sets[sp]["ca"].add(rec["canonical_artist"])
        by_sp_sets[sp]["shingle"].update(file_shingles[md5_hex])

    overlap_checks = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for field in ("md5", "sha256", "g2", "ck", "ca", "shingle"):
            inter = len(by_sp_sets[a][field] & by_sp_sets[b][field])
            overlap_checks[f"split_{a}_vs_{b}_{field}"] = inter
            assert inter == 0, f"Leakage between split {a} and {b} on {field}: {inter}"

    all_kept_g2 = by_sp_sets[0]["g2"] | by_sp_sets[1]["g2"] | by_sp_sets[2]["g2"]
    all_kept_md5 = by_sp_sets[0]["md5"] | by_sp_sets[1]["md5"] | by_sp_sets[2]["md5"]
    all_kept_sha = by_sp_sets[0]["sha256"] | by_sp_sets[1]["sha256"] | by_sp_sets[2]["sha256"]
    all_kept_ck = by_sp_sets[0]["ck"] | by_sp_sets[1]["ck"] | by_sp_sets[2]["ck"]
    reserved_checks = {
        "kept_vs_reserved_group_key_v2": len(all_kept_g2 & res_g2),
        "kept_vs_reserved_md5": len(all_kept_md5 & res_md5),
        "kept_vs_reserved_sha256": len(all_kept_sha & res_sha),
        "kept_vs_reserved_composition_key": len(all_kept_ck & res_ck),
        "kept_vs_screened_70_groups": len(all_kept_g2 & set(man70["group_key_v2"])),
        "kept_vs_calibration_groups": len(all_kept_g2 & set(m[m.composition_id.isin(set(cal.composition_id))]["group_key_v2"])),
    }
    for k, v in reserved_checks.items():
        assert v == 0, f"Reserved leakage check failed: {k}={v}"

    # Write dataset and full local audit artifacts
    args.out.mkdir(parents=True, exist_ok=True)
    ix = np.asarray(kept_indices, dtype=np.int64)
    out_npz = args.out / "band_data.npz"
    np.savez_compressed(
        out_npz,
        x=x_all[ix],
        chord=chord_all[ix],
        groove=groove_all[ix],
        split=np.asarray(new_splits, dtype=np.int64),
        style=style_all[ix],
    )
    out_win = args.out / "windows.json"
    out_win.write_text(json.dumps(new_windows, separators=(",", ":")), encoding="utf-8")

    # Save complete song-level manifest CSV
    csv_path = args.out / "clean_songs_manifest.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "md5", "sha256", "composition_id", "group_key_v2", "v2_split", "artist", "title",
            "canonical_artist", "canonical_title", "style", "drums_observed", "n_windows",
            "status", "assigned_split", "exclusion_reasons", "fp_matched_reserved_cids",
        ]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for md5_hex, rec in sorted(file_records.items()):
            reasons = excluded_reasons.get(md5_hex, [])
            writer.writerow({
                "md5": md5_hex, "sha256": rec["sha256"], "composition_id": rec["composition_id"],
                "group_key_v2": rec["group_key_v2"], "v2_split": rec["v2_split"],
                "artist": rec["artist"], "title": rec["title"],
                "canonical_artist": rec["canonical_artist"], "canonical_title": rec["canonical_title"],
                "style": rec["style"], "drums_observed": rec["drums_observed"], "n_windows": rec["n_windows"],
                "status": "excluded" if reasons else "kept",
                "assigned_split": "" if reasons else {0: "train", 1: "val", 2: "test"}[md5_split[md5_hex]],
                "exclusion_reasons": ";".join(reasons),
                "fp_matched_reserved_cids": ";".join(fp_match_details.get(md5_hex, [])),
            })

    split_names = {0: "train", 1: "val", 2: "test"}
    win_counts = Counter(split_names[s] for s in new_splits)
    style_split_counts = Counter((split_names[w["split"]], w["style"]) for w in new_windows)
    labeled_win_counts = Counter(split_names[w["split"]] for w in new_windows if w["style"] != "unknown")
    reason_counts = Counter(r for rs in excluded_reasons.values() for r in rs)

    excluded_details = [
        {
            "md5": md5_hex, "composition_id": file_records[md5_hex]["composition_id"],
            "group_key_v2": file_records[md5_hex]["group_key_v2"], "v2_split": file_records[md5_hex]["v2_split"],
            "artist": file_records[md5_hex]["artist"], "title": file_records[md5_hex]["title"],
            "n_windows": file_records[md5_hex]["n_windows"], "reasons": reasons,
            "fp_matched_reserved_cids": fp_match_details.get(md5_hex, []),
        }
        for md5_hex, reasons in sorted(excluded_reasons.items())
    ]

    audit_report = {
        "data_version": DATA_VERSION,
        "seed": args.seed,
        "inputs": {
            "source_npz": str(npz_path), "source_npz_sha256": sha256_file(npz_path),
            "source_windows": str(win_path), "source_windows_sha256": sha256_file(win_path),
            "v2_splits_parquet": str(splits_path), "v2_splits_sha256": sha256_file(splits_path),
            "v2_songs_parquet": str(songs_path), "v2_songs_sha256": sha256_file(songs_path),
            "screened_70_manifest": str(man70_path), "screened_70_sha256": sha256_file(man70_path),
            "calibration_manifest": str(cal_path), "calibration_sha256": sha256_file(cal_path),
        },
        "outputs": {
            "band_data_npz": str(out_npz), "band_data_npz_sha256": sha256_file(out_npz),
            "windows_json": str(out_win), "clean_songs_manifest_csv": str(csv_path),
        },
        "reserved_splits_excluded": sorted(RESERVED_SPLITS),
        "reserved_groups_count": len(res_g2),
        "reserved_fingerprint_coverage": fp_coverage,
        "source_corpus_files": len(file_records),
        "source_corpus_windows": len(windows),
        "unmatched_in_manifest_count": len(unmatched_md5s),
        "unmatched_decision": "Zero unmatched files; policy is conservative exclusion if any occur.",
        "excluded_files_total": len(excluded_reasons),
        "excluded_reason_counts": dict(reason_counts),
        "kept_files_total": len(final_kept_md5s),
        "kept_files_by_split": {split_names[s]: len(by_sp_sets[s]["md5"]) for s in (0, 1, 2)},
        "kept_v2_groups_by_split": {split_names[s]: len(by_sp_sets[s]["g2"]) for s in (0, 1, 2)},
        "kept_artists_by_split": {split_names[s]: len(by_sp_sets[s]["ca"]) for s in (0, 1, 2)},
        "kept_windows_by_split": dict(win_counts),
        "kept_labeled_windows_by_split": dict(labeled_win_counts),
        "kept_windows_by_split_and_style": {f"{sp}:{st}": cnt for (sp, st), cnt in sorted(style_split_counts.items())},
        "train_val_test_overlap_checks": overlap_checks,
        "reserved_exclusion_checks": reserved_checks,
        "excluded_files_detail": excluded_details,
    }
    audit_path = args.out / "clean_dataset_audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "source_files": len(file_records),
        "unmatched": len(unmatched_md5s),
        "excluded_files": len(excluded_reasons),
        "excluded_reasons": dict(reason_counts),
        "kept_files": len(final_kept_md5s),
        "kept_windows": dict(win_counts),
        "kept_labeled_windows": dict(labeled_win_counts),
        "kept_by_split_style": audit_report["kept_windows_by_split_and_style"],
        "all_overlap_zero": all(v == 0 for v in overlap_checks.values()) and all(v == 0 for v in reserved_checks.values()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
