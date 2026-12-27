"""Build a curriculum of actual repeated four-note motifs for accompaniment training."""

import argparse
from itertools import pairwise
import json
from pathlib import Path


def phrases(notes):
    sequence = sorted(notes, key=lambda note: note[1])
    signatures = {}
    for index in range(len(sequence) - 3):
        phrase = sequence[index:index + 4]
        signature = tuple((b[1] - a[1], b[2] - a[2]) for a, b in pairwise(phrase))
        if any(interval for _, interval in signature):
            signatures.setdefault(signature, phrase)
    return signatures


def recurring_windows(windows):
    for window in windows:
        lead = window["roles"]["lead"]
        first, second = sorted({note[0] for note in lead})
        left = phrases([note for note in lead if note[0] == first])
        right = phrases([note for note in lead if note[0] == second])
        match = next((signature for signature in left if signature in right), None)
        if match is not None:
            yield dict(window, roles=dict(window["roles"], lead=left[match] + right[match]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(recurring_windows(json.loads(args.data.read_bytes())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    print({split: sum(row["split"] == split for row in rows) for split in ("train", "val")}, flush=True)


if __name__ == "__main__":
    main()
