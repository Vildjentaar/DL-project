"""Score aligned 4/4 MIDI comparisons for the approved screened population."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from mido import MidiFile
import numpy as np

from songgen.cover.character import source_harmony, track_pitch_events
from songgen.cover.pilot_data import read_parts


CONDITIONS = ("reference", "rule_based", "learned")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def event_f1(a, b):
    return ratio(2 * len(a & b), len(a) + len(b))


def load_condition(root, spec, bars):
    path = root / spec["midi"]
    raw = path.read_bytes()
    midi, parts = MidiFile(path), read_parts(raw)
    if not parts:
        raise ValueError(f"{path}: expected non-empty, synchronous 4/4 MIDI")
    lead, riff = spec["lead_tracks"], spec["riff_tracks"]
    if set(lead) & set(riff):
        raise ValueError(f"{path}: lead and riff tracks must be distinct")
    available_tracks = {key[0] for key in parts}
    if not set(lead + riff) <= available_tracks:
        raise ValueError(f"{path}: a declared lead or riff track has no note events")
    end = bars * 16
    attacks, accents, riff_events = set(), set(), set()
    for key, notes in parts.items():
        track, channel, program, _ = key
        if track in lead:
            continue
        role = "drums" if channel == 9 else "bass" if 32 <= program <= 39 else "harmony"
        attacks.update((role, step) for step, _, _ in notes if 0 <= step < end)
        if track in riff and channel != 9:
            riff_events.update((step, pitch) for step, pitch, _ in notes if 0 <= step < end)
        velocities = [(round(4 * tick / midi.ticks_per_beat), velocity)
                      for tick, _, _, velocity in track_pitch_events(midi, key)]
        velocities = [(step, vel) for step, vel in velocities if 0 <= step < end]
        if velocities:
            level = float(np.median([vel for _, vel in velocities]))
            accents.update((role, step) for step, vel in velocities if vel > level)
    activity = np.bincount([step // 16 for _, step in attacks], minlength=bars)
    backing = {key: notes for key, notes in parts.items() if key[0] not in lead}
    chords = source_harmony(midi, backing, None, bars * 2, use_markers=False)
    labels = source_harmony(midi, backing, None, bars * 2) if spec.get("gold_chord_markers") else []
    return chords, labels, activity, accents, riff_events


def quality(chord):
    return "major" if 4 in chord.tones else "minor" if 3 in chord.tones else None


def riff_consistency(events, spans):
    normalized = []
    for left, right in spans:
        notes = sorted((step - left, pitch) for step, pitch in events if left <= step < right)
        normalized.append({(step, (pitch - notes[0][1]) % 12) for step, pitch in notes} if notes else set())
    scores = [event_f1(a, b) for a, b in combinations(normalized, 2)]
    scores = [score for score in scores if score is not None]
    return {"mean_f1": float(np.mean(scores)) if scores else None,
            "nonempty_placements": sum(map(bool, normalized)), "placements": len(spans)}


def score_case(root, case):
    bars, spans = case.get("bars", 8), case["motif_spans"]
    if bars < 1 or any(not 0 <= left < right <= bars * 16 for left, right in spans):
        raise ValueError(f"{case['id']}: motif spans must lie within the MIDI window")
    reference = load_condition(root, case["reference"], bars)
    explicit = [c if c and c.origin == "marker" else None for c in reference[1]]
    gold = explicit if any(explicit) else reference[0]
    gold_kind = "reference_markers" if any(explicit) else "reference_midi_inference"
    root_slots = sum(c is not None for c in gold)
    quality_slots = sum(c is not None and quality(c) is not None for c in gold)
    result = {}
    for name in CONDITIONS:
        chords, _, activity, accents, riff = reference if name == "reference" else load_condition(root, case[name], bars)
        agree = [(a, b) for a, b in zip(gold, chords) if a is not None and b is not None]
        root_hits = sum(a.root == b.root for a, b in agree)
        quality_hits = sum(a.root == b.root and quality(a) is not None and quality(a) == quality(b)
                           for a, b in agree)
        correlation = (float(np.corrcoef(reference[2], activity)[0, 1])
                       if reference[2].std() > 0 and activity.std() > 0 else None)
        result[name] = {
            "root_accuracy": ratio(root_hits, root_slots),
            "root_and_major_minor_accuracy": ratio(quality_hits, quality_slots),
            "root_slots_with_predictions": len(agree),
            "inferred_major_minor_slots": sum(c is not None and quality(c) is not None for c in chords),
            "bar_activity_correlation": correlation,
            "accent_f1": event_f1(reference[3], accents),
            "accent_events": len(accents),
            "reference_accent_events": len(reference[3]),
            "riff_consistency": riff_consistency(riff, spans),
        }
    return {"id": case["id"], "chord_reference": gold_kind, "root_slots": root_slots,
            "major_minor_slots": quality_slots, "conditions": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON containing approved_group_ids and aligned cases")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    approved = manifest["approved_group_ids"]
    cases = manifest["cases"]
    ids = [case["id"] for case in cases]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(approved):
        raise ValueError("Cases must be unique, nonempty and drawn from the approved group list")
    rows = [score_case(args.manifest.parent, case) for case in cases]
    args.out.write_text(json.dumps({"groups_scored": len(rows), "cases": rows}, indent=2,
                                   ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
