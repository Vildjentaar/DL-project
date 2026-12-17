"""Evaluate lead-only harmony against human-checked POP909-CL chord labels."""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import md5
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from mido import MidiFile
from mido.midifiles.meta import KeySignatureError
import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_cover import load_planner
from songgen.cover.band_plan import SLOTS, STEPS, melody_features, monophonic
from songgen.cover.pilot_data import read_parts


ROOTS = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
WIDTH = SLOTS * STEPS


def fingerprints(notes):
    intervals = [(p2 - p1, t2 - t1) for (t1, p1, _), (t2, p2, _) in zip(notes, notes[1:])]
    return {tuple(intervals[i:i + 11]) for i in range(len(intervals) - 10)}


def markers(midi):
    tick = 0
    changes = {}
    for message in midi.tracks[0]:
        tick += message.time
        if message.type == "marker":
            match = re.fullmatch(r"([A-G])([#b]*)(?::(.*))?", message.text.strip())
            root = None
            triad = None
            if match:
                pitch, accidentals, symbol = match.groups()
                root = (ROOTS[pitch] + accidentals.count("#") - accidentals.count("b")) % 12
                quality = re.fullmatch(r"(M|m)(?:/[A-G][#b]*)?", symbol or "")
                if quality:
                    triad = 3 * root + int(quality[1] == "m")
            step = (tick * 8 + midi.ticks_per_beat) // (2 * midi.ticks_per_beat)
            changes[step] = (root, triad)
    return sorted(changes), changes


def labels(start, times, changes):
    roots = np.full(SLOTS, -100, dtype=np.int64)
    triads = np.full(SLOTS, -100, dtype=np.int64)
    for slot in range(SLOTS):
        begin = start + slot * STEPS
        first = bisect_right(times, begin) - 1
        last = bisect_right(times, begin + STEPS - 1) - 1
        if first >= 0 and first == last:
            root, triad = changes[times[first]]
            if root is not None:
                roots[slot] = root
            if triad is not None:
                triads[slot] = triad
    return roots, triads


@torch.inference_mode()
def evaluate(checkpoint, x, target, triads):
    model = load_planner(checkpoint)
    logits = torch.cat([model(batch)[0] for batch in x.split(96)])
    root_logits = logits.unflatten(-1, (12, 3)).logsumexp(-1)
    keep = target >= 0
    result = {
        "root_accuracy": (root_logits[keep].argmax(-1) == target[keep]).float().mean().item(),
        "root_nll": F.cross_entropy(root_logits[keep], target[keep]).item(),
    }
    triad_slots = triads >= 0
    if triad_slots.any():
        result["major_minor_root_and_quality_accuracy"] = (
            logits[triad_slots].argmax(-1) == triads[triad_slots]
        ).float().mean().item()
    return result


def load_pieces(archive_path, manifest_path):
    corpus = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {record["md5"] for record in corpus}
    lead_fingerprints = set()
    for record in corpus:
        lead_fingerprints.update(fingerprints(record["lead"]))
    excluded = Counter()
    pieces = []
    with ZipFile(archive_path) as archive:
        for path in sorted(archive.namelist()):
            if not path.startswith("POP909_processed/") or not path.endswith(".mid"):
                continue
            raw = archive.read(path)
            if md5(raw).hexdigest() in hashes:
                excluded["exact_midi"] += 1
                continue
            try:
                parts = read_parts(raw)
                midi = MidiFile(file=BytesIO(raw))
            except (OSError, EOFError, ValueError, IndexError, KeySignatureError):
                excluded["parse_error"] += 1
                continue
            lead = monophonic([event for key, notes in parts.items() if key[-1] == "melody" for event in notes])
            if not lead:
                excluded["meter_or_missing_lead"] += 1
                continue
            phrases = fingerprints(lead)
            if phrases & lead_fingerprints:
                excluded["matching_transposition_invariant_12_note_phrase"] += 1
                continue
            times, changes = markers(midi)
            windows = []
            for start in range(0, lead[-1][0] + 1, WIDTH):
                melody = [(pos - start, pitch, duration) for pos, pitch, duration in lead
                          if pos < start + WIDTH and pos + duration > start]
                target, triad = labels(start, times, changes)
                if len(melody) >= 12 and np.count_nonzero(target >= 0) >= 8:
                    windows.append((melody_features(melody), target, triad))
            if windows:
                pieces.append((path, phrases, windows))
            else:
                excluded["no_eligible_window"] += 1
    return pieces, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("gigamidi_manifest", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    pieces, excluded = load_pieces(args.archive, args.gigamidi_manifest)
    if not pieces:
        parser.error("No eligible POP909-CL windows")
    x, y, triads = zip(*(window for _, _, windows in pieces for window in windows))
    x, y = torch.as_tensor(np.stack(x)), torch.as_tensor(np.stack(y))
    triads = torch.as_tensor(np.stack(triads))
    result = {"dataset": "POP909-CL", "pieces": len(pieces), "windows": len(x), "root_slots": int((y >= 0).sum()),
              "major_minor_slots": int((triads >= 0).sum()),
              "excluded": dict(excluded),
              "models": {path.parent.name: evaluate(path, x, y, triads) for path in args.checkpoints}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
