"""Find exact transposition-invariant motif candidates across pitched MIDI channels."""

import argparse
from collections import defaultdict, deque
from itertools import pairwise
import json
from pathlib import Path
import tarfile

from mido import MidiFile


def notes_by_voice(midi):
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Expected synchronous tracks with beat-based MIDI time")
    voices = defaultdict(list)
    for track_id, track in enumerate(midi.tracks):
        tick = 0
        active = defaultdict(deque)
        for event_id, msg in enumerate(track):
            tick += msg.time
            if msg.type not in {"note_on", "note_off"} or msg.channel == 9:
                continue
            key = msg.channel, msg.note
            if msg.type == "note_on" and msg.velocity:
                active[key].append((tick, msg.velocity, event_id))
            elif active.get(key):
                start, velocity, note_id = active[key].popleft()
                if tick > start:
                    voices[track_id, msg.channel].append((start, msg.note, tick - start, velocity, note_id))
    return voices


def extract(midi, sizes=(4, 8), limit=10):
    resolution = midi.ticks_per_beat
    grouped = defaultdict(list)

    def grid(tick):
        return (8 * tick + resolution) // (2 * resolution)

    for (track, channel), notes in notes_by_voice(midi).items():
        by_step = defaultdict(list)
        for note in notes:
            by_step[grid(note[0])].append(note)
        for projection in (max, min):
            sequence = [(step, projection(chord, key=lambda note: note[1])) for step, chord in sorted(by_step.items())]
            for size in sizes:
                for start in range(len(sequence) - size + 1):
                    window = sequence[start:start + size]
                    time, phrase = zip(*window)
                    gaps = tuple(b - a for a, b in pairwise(time))
                    if max(gaps) > 8:
                        continue
                    intervals = tuple(b[1] - a[1] for a, b in pairwise(phrase))
                    if not any(intervals):
                        continue
                    grouped[intervals, gaps].append((time[0], time[-1], track, channel, phrase))

    results = []
    for (intervals, gaps), hits in grouped.items():
        unique = sorted(set(hits))
        # Keep simultaneous doublings as evidence of instrumentation, not extra time occurrences.
        times = []
        end = -1
        for hit in unique:
            if hit[0] > end:
                times.append(hit)
                end = hit[1]
        if len(times) < 2:
            continue
        _, _, _, _, phrase = times[0]
        begin = phrase[0][0]
        canonical = [{"pitch": pitch, "onset": (tick - begin) / resolution,
                      "duration": duration / resolution, "velocity": velocity}
                     for tick, pitch, duration, velocity, _ in phrase]
        results.append({
            "canonical_content": {
                "length_beats": max(note["onset"] + note["duration"] for note in canonical), "notes": canonical,
            },
            "matching_features": {"pitch_intervals": intervals, "onset_gaps_sixteenths": gaps},
            "track_count": len({hit[2] for hit in unique}),
            "occurrences": [{"track_id": tr, "channel": ch, "start_beat": notes[0][0] / resolution,
                             "source_note_ids": [note[4] for note in notes],
                             "transposition": notes[0][1] - phrase[0][1]}
                            for _, _, tr, ch, notes in times],
        })
    results.sort(key=lambda item: (-len(item["occurrences"]), -len(item["canonical_content"]["notes"]),
                                   item["occurrences"][0]["start_beat"]))
    for index, item in enumerate(results[:limit], 1):
        item["motif_id"] = f"M{index:03}"
    return results[:limit]


def first_scaffold(candidates):
    """Adapt a short candidate to the existing generator's one-bar input."""
    for source, motifs in candidates.items():
        for motif in motifs:
            notes = motif["canonical_content"]["notes"]
            if len(notes) != 4 or any(not 40 <= n["pitch"] <= 95 for n in notes):
                continue
            starts = [round(note["onset"] * 4) for note in notes]
            if len(set(starts)) != len(notes) or starts[-1] >= 16:
                continue
            quantized = []
            for index, (note, start) in enumerate(zip(notes, starts)):
                end = starts[index + 1] if index + 1 < len(starts) else 16
                duration = min(end - start, max(1, round(note["duration"] * 4)))
                quantized.append({**note, "onset": start / 4, "duration": duration / 4})
            return {"motif_id": motif["motif_id"], "source": source, "source_occurrence": motif["occurrences"][0],
                    "canonical_content": {"length_beats": 4, "notes": quantized}}
    raise ValueError("No four-note candidate fits the one-bar lead format")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MIDI file, or TAR.GZ with --audit")
    parser.add_argument("--audit", type=Path, help="Rock audit JSON with archive member paths")
    parser.add_argument("--tracks", type=int, default=12)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scaffold", type=Path, help="Write the first candidate that fits the one-bar generator")
    args = parser.parse_args()
    if min(args.tracks, args.limit) < 1:
        parser.error("limits must be positive")
    if args.audit:
        audit = json.loads(args.audit.read_bytes())
        shortlist = [row for row in audit["tracks"] if row.get("motif_candidate") and
                     not row.get("duplicate_of") and len(row["file_role_hints"]) == 3]
        remaining = {row["archive_member"]: row["msd_track_id"] for row in shortlist[:args.tracks]}
        result = {}
        with tarfile.open(args.source, "r|*") as archive:
            for member in archive:
                if member.name not in remaining or not member.isfile():
                    continue
                with archive.extractfile(member) as stream:
                    result[remaining.pop(member.name)] = extract(MidiFile(file=stream), limit=args.limit)
                if not remaining:
                    break
        if remaining or not result:
            parser.error("The archive did not contain the selected motif candidates")
    else:
        result = {args.source.name: extract(MidiFile(args.source), limit=args.limit)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.scaffold:
        try:
            scaffold = first_scaffold(result)
        except ValueError as error:
            parser.error(str(error))
        args.scaffold.parent.mkdir(parents=True, exist_ok=True)
        args.scaffold.write_text(json.dumps(scaffold, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(map(len, result.values()))} motif candidates from {len(result)} files", flush=True)


if __name__ == "__main__":
    main()
