"""Prepare Rock examples confirmed in LMD-matched and the artist-labelled Clean corpus."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .pilot_data import make_windows


def build(root, links, seed):
    groups = defaultdict(set)
    eligible = []
    for link in links:
        kept = [row for row in link["clean"] if row["status"] == "kept"]
        if len({row["split"] for row in kept}) != 1:
            continue
        row = min(kept, key=lambda value: value["file"])
        # Exclude known near-duplicate clusters or artists spanning the supplied splits.
        for value in kept:
            groups[("artist", value["artist"])].add(value["split"])
            if value["dedupe_group"]:
                groups[("dedupe", value["dedupe_group"])].add(value["split"])
        eligible.append((link["sha256"], row))

    examples = []
    used = Counter()
    dropped = Counter()
    for digest, row in eligible:
        artist, group = row["artist"], row["dedupe_group"]
        if len(groups[("artist", artist)]) > 1 or (group and len(groups[("dedupe", group)]) > 1):
            dropped["group_spans_splits"] += 1
            continue
        source = (root / row["file"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"MIDI path outside Clean data root: {row['file']}")
        if not source.is_file():
            dropped["missing"] += 1
            continue
        data = source.read_bytes()
        if sha256(data).hexdigest() != digest:
            dropped["hash_mismatch"] += 1
            continue
        windows = list(make_windows(data, row["file"], seed))
        if windows:
            used[row["split"]] += 1
            examples.extend(dict(window, split=row["split"], artist=artist, source_sha256=digest)
                            for window in windows)
    return examples, used, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean_root", type=Path)
    parser.add_argument("overlap", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    links = json.loads(args.overlap.read_bytes())["rows"]
    windows, used, dropped = build(args.clean_root.resolve(), links, args.seed)
    for split in ("train", "val", "test"):
        if not used[split]:
            parser.error(f"No usable data in {split} split")
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, held_out in (("pilot_data.json", False), ("test_data.json", True)):
        rows = [window for window in windows if (window["split"] == "test") == held_out]
        (args.out / filename).write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    summary = {"track_ids": dict(used), "windows": dict(Counter(row["split"] for row in windows)),
               "excluded": dict(dropped), "seed": args.seed}
    (args.out / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
