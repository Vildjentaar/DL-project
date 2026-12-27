"""Export a Mode E tab_pick_v1 rhythm track for the Metal GTX Full SFZ."""

import argparse
import json
from collections import Counter
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack


# From the Full preset's Sus_Down, Sus_Up, Mute_Down and Mute_Up SFZ
# groups. MIDI pitch 60 is C4 in the preset's note naming convention.
KEYSWITCHES = {(False, "down"): 17, (False, "up"): 18,
               (True, "down"): 20, (True, "up"): 21}


def export_rhythm(midi, stroke_plan):
    rhythm, = (track for track in midi.tracks if track.name == "rhythm")
    if midi.ticks_per_beat % 4:
        raise ValueError("Expected a MIDI resolution divisible by four")
    ticks_per_step = midi.ticks_per_beat // 4
    by_step = {}
    for stroke in stroke_plan:
        step = stroke["step"]
        if step in by_step:
            raise ValueError(f"Duplicate stroke at step {step}")
        by_step[step] = KEYSWITCHES[stroke["palm_muted"], stroke["pick"]]

    timeline = []
    attacks = {}
    channels = set()
    tick = 0
    for event in rhythm:
        tick += event.time
        if event.type not in ("note_on", "note_off", "pitchwheel"):
            continue
        channels.add(event.channel)
        if event.type != "pitchwheel" and event.note in KEYSWITCHES.values():
            raise ValueError("Rhythm pitch overlaps the instrument's keyswitch range")
        if event.type == "note_on" and event.velocity:
            attacks.setdefault(tick // ticks_per_step, tick)
        timeline.append((tick, 2, event))
    if not attacks or attacks.keys() != by_step.keys() or len(channels) != 1:
        raise ValueError("Rhythm attacks and stroke plan must match on a single channel")
    channel, = channels
    switches = Counter()
    current = None
    for step, attack in sorted(attacks.items()):
        key = by_step[step]
        if key == current:
            continue
        # Apply the switch immediately before its attack, including at tick zero.
        timeline.append((attack, 0, Message("note_on", note=key, velocity=100, channel=channel)))
        timeline.append((attack + 1, 1, Message("note_off", note=key, velocity=0, channel=channel)))
        current = key
        switches[key] += 1

    conductor = MidiTrack()
    conductor.append(MetaMessage("track_name", name="Tempo"))
    tick = previous = 0
    for event in midi.merged_track:
        tick += event.time
        if event.type in ("set_tempo", "time_signature"):
            conductor.append(event.copy(time=tick - previous))
            previous = tick
    guitar = MidiTrack()
    guitar.append(MetaMessage("track_name", name="rhythm"))
    previous = 0
    for tick, _, event in sorted(timeline, key=lambda row: row[:2]):
        guitar.append(event.copy(time=tick - previous))
        previous = tick
    return MidiFile(type=1, ticks_per_beat=midi.ticks_per_beat, tracks=[conductor, guitar]), switches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cover_midi", type=Path)
    parser.add_argument("cover_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.cover_report.read_text(encoding="utf-8"))
    plan = report["edits"]["guitar_performance_v1"]["stroke_plan"]
    midi, switches = export_rhythm(MidiFile(args.cover_midi), plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        midi.save(file=handle)
    counts = {f"{'mute' if mute else 'sustain'}_{pick}": switches[key]
              for (mute, pick), key in KEYSWITCHES.items()}
    print(json.dumps({"rhythm_attacks": len(plan), "keyswitch_changes": counts}))


if __name__ == "__main__":
    main()
