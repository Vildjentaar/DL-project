"""Inspect MIDI tracks and find repeated pitched patterns on a selected channel."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import pairwise
import json
from pathlib import Path

from mido import MidiFile


def inspect_midi(path):
    return inspect_midi_bytes(path.read_bytes())


def inspect_midi_bytes(data):
    midi = MidiFile(file=BytesIO(data))
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Expected synchronized tracks with a beat-based time division")

    report = {"sha256": sha256(data).hexdigest(), "format": midi.type,
              "ticks_per_beat": midi.ticks_per_beat, "last_note_event_tick": 0,
              "meter_events": [], "tracks": []}
    onsets = {}
    for index, track in enumerate(midi.tracks):
        tick = 0
        programs = defaultdict(int)
        used_programs = defaultdict(set)
        channel_notes = defaultdict(list)
        for message in track:
            tick += message.time
            if message.type in {"note_on", "note_off"}:
                report["last_note_event_tick"] = max(tick, report["last_note_event_tick"])
            if message.type == "time_signature":
                report["meter_events"].append({"tick": tick, "track": index,
                                               "meter": f"{message.numerator}/{message.denominator}"})
            elif message.type == "program_change":
                programs[message.channel] = message.program
            elif message.type == "note_on" and message.velocity > 0:
                channel = message.channel
                channel_notes[channel].append((tick, message.note))
                if channel != 9:
                    used_programs[channel].add(programs[channel])

        channels = []
        for channel, notes in sorted(channel_notes.items()):
            onsets[index, channel] = notes
            channels.append({"channel": channel, "drums": channel == 9, "note_onsets": len(notes),
                             "programs_on_track": sorted(used_programs[channel]),
                             "simultaneous_onsets": sum(n > 1 for n in Counter(t for t, _ in notes).values())})
        report["tracks"].append({"index": index, "name": track.name, "channels": channels})
    return report, onsets


def repeated_motifs(notes, ticks_per_beat, size):
    # Quantize onset gaps to sixteenth notes. Chords and colliding onsets break a phrase.
    pitches_at_step = defaultdict(list)
    for tick, pitch in notes:
        step = (tick * 8 + ticks_per_beat) // (2 * ticks_per_beat)
        pitches_at_step[step].append((tick, pitch))

    matches = defaultdict(list)
    previous_end = {}
    window = []
    for step, events in sorted(pitches_at_step.items()):
        if len(events) != 1 or (window and step - window[-1][0] > 8):
            window.clear()
        if len(events) != 1:
            continue
        tick, pitch = events[0]
        window.append((step, tick, pitch))
        window = window[-size:]
        if len(window) < size:
            continue

        gaps = tuple(b[0] - a[0] for a, b in pairwise(window))
        intervals = tuple(b[2] - a[2] for a, b in pairwise(window))
        if sum(interval != 0 for interval in intervals) < 2:
            continue
        key = intervals, gaps
        if window[0][0] <= previous_end.get(key, -1):
            continue
        previous_end[key] = step
        matches[key].append({"start_tick": window[0][1], "start_pitch": window[0][2]})

    motifs = [{"pitch_intervals": intervals, "onset_gaps_in_sixteenths": gaps,
               "occurrences": occurrences} for (intervals, gaps), occurrences in matches.items()
              if len(occurrences) >= 2]
    return sorted(motifs, key=lambda motif: (-len(motif["occurrences"]), motif["occurrences"][0]["start_tick"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MIDI file or directory of MIDI files")
    parser.add_argument("--track", type=int, help="Zero-based MIDI track index for motif extraction")
    parser.add_argument("--channel", type=int, help="Zero-based MIDI channel for motif extraction")
    parser.add_argument("--notes", type=int, default=4, help="Number of onsets per motif (default: 4)")
    args = parser.parse_args()
    extracting = args.track is not None or args.channel is not None
    if extracting and (args.track is None or args.channel is None or not args.input.is_file()):
        parser.error("For motif extraction, give a single MIDI file and both --track and --channel")
    if args.notes < 3:
        parser.error("--notes must be at least 3")

    paths = ([args.input] if args.input.is_file() else
             sorted(path for path in args.input.rglob("*") if path.is_file() and path.suffix.lower() in {".mid", ".midi"}))
    if not paths:
        parser.error("No MIDI files found")

    reports = []
    for path in paths:
        try:
            report, onsets = inspect_midi(path)
        except (OSError, ValueError, EOFError, IndexError, KeyError) as error:
            reports.append({"path": str(path), "error": f"{type(error).__name__}: {error}"})
            continue
        if extracting:
            notes = onsets.get((args.track, args.channel))
            if args.channel == 9 or not notes:
                parser.error("Selected track and channel must contain pitched note onsets")
            report["motifs"] = {"track": args.track, "channel": args.channel, "notes": args.notes,
                                "candidates": repeated_motifs(notes, report["ticks_per_beat"], args.notes)}
        reports.append({"path": str(path), **report})

    print(json.dumps(reports, indent=2))
    return 0 if any("error" not in report for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
