"""Join tagged LMD Rock MIDI versions to the Clean manifest by file SHA-256."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tarfile

import duckdb

from .rock_audit import genre_ids


def compare(archive_path, labels_path, manifest):
    ids = genre_ids(labels_path, "Rock")
    by_digest = defaultdict(list)
    with duckdb.connect() as connection:
        records = connection.execute("""
            SELECT source_sha256, composition_id, artist, status, split, has_all_four_roles, dedupe_group
            FROM read_parquet(?) WHERE source_sha256 IS NOT NULL
        """, [str(manifest)]).fetchall()
    fields = ("file", "artist", "status", "split", "four_roles", "dedupe_group")
    for digest, *values in records:
        by_digest[digest].append(dict(zip(fields, values)))

    links = defaultdict(set)
    visited = set()
    scanned = matched = 0
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            track = name.parent.name
            if track not in ids or name.suffix.lower() not in {".mid", ".midi"}:
                continue
            visited.add(track)
            scanned += 1
            with archive.extractfile(member) as stream:
                digest = sha256(stream.read()).hexdigest()
            if digest in by_digest:
                links[digest].add(track)
                matched += 1

    rows = [{"sha256": digest, "rock_ids": sorted(tracks), "clean": by_digest[digest]}
            for digest, tracks in sorted(links.items())]
    clean = {record["file"]: record for row in rows for record in row["clean"]}
    kept = [record for record in clean.values() if record["status"] == "kept"]
    summary = {"rock_msd_track_ids": len(visited), "rock_midi_versions": scanned,
               "identical_midi_versions": matched,
               "matched_rock_track_ids": len({track for tracks in links.values() for track in tracks}),
               "clean_files": len(clean), "clean_kept": len(kept),
               "clean_kept_four_roles": sum(record["four_roles"] for record in kept),
               "kept_by_split": dict(Counter(record["split"] for record in kept))}
    return {"summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmd_matched", type=Path)
    parser.add_argument("tagtraum_cd2c", type=Path)
    parser.add_argument("clean_manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.lmd_matched, args.tagtraum_cd2c, args.clean_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["summary"], flush=True)


if __name__ == "__main__":
    main()
