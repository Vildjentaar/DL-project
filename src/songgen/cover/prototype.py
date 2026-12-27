"""Build a paired eight-bar rock baseline from a manually selected motif."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from ..data.drums import CLASS_INDEX, class_to_gm
from ..tokens.encode import Event
from ..tokens.vocab import ROLES, N_POS


BARS = 8
TICKS_PER_BEAT = 480
TICKS_PER_STEP = TICKS_PER_BEAT // 4
PROGRAMS = {"bass": 33, "rhythm": 29, "lead": 30}
CHANNELS = {"drums": 9, "bass": 0, "rhythm": 1, "lead": 2}


def grid_value(beats: float) -> int:
    steps = beats * 4
    if steps != round(steps):
        raise ValueError("The prototype expects motif notes on a sixteenth-note grid.")
    return round(steps)


def load_motif(path: Path) -> list[Event]:
    source = json.loads(path.read_text(encoding="utf-8"))
    events = []
    for note in source["canonical_content"]["notes"]:
        pitch = note["pitch"]
        onset = grid_value(note["onset"])
        duration = grid_value(note["duration"])
        if type(pitch) is not int or not 0 <= pitch <= 127 or onset < 0 or duration < 1 or onset + duration > N_POS:
            raise ValueError("Each note must have a MIDI pitch and fit entirely within one 4/4 bar.")
        events.append(Event(0, onset, pitch, duration))
    if not events or min(event.pos for event in events) != 0:
        raise ValueError("The motif must contain a note at its start.")
    last_end = {}
    for event in sorted(events):
        if event.pos < last_end.get(event.value, 0):
            raise ValueError("Overlapping notes of the same pitch are ambiguous in MIDI.")
        last_end[event.value] = event.pos + event.dur
    return sorted(events)


def arrange(motif: list[Event], placement: tuple[int, int]) -> dict[str, list[Event]]:
    roles = {role: [] for role in ROLES}
    roles["lead"] = [event._replace(bar=bar) for bar in placement for event in motif]

    # The first motif pitch is a tonic proxy for the toy accompaniment.
    tonic = motif[0].value % 12
    offsets = [0, 0, 3, 5, 0, 0, 10, 0]
    for bar, offset in enumerate(offsets):
        bass = 36 + (tonic + offset) % 12
        kick_steps = {0, 6, 8, 14}
        if bar in placement:
            bass = 36 + tonic
            kick_steps.update(event.pos for event in motif if event.pos not in {4, 12})
        roles["drums"].extend(Event(bar, pos, CLASS_INDEX["closed_hat"]) for pos in range(0, N_POS, 2))
        roles["drums"].extend(Event(bar, pos, CLASS_INDEX["snare"]) for pos in (4, 12))
        roles["drums"].extend(Event(bar, pos, CLASS_INDEX["kick"]) for pos in sorted(kick_steps))
        roles["bass"].extend(Event(bar, pos, bass, 2) for pos in (0, 4, 6, 8, 12, 14))
        roles["rhythm"].extend(
            Event(bar, pos, pitch, 2)
            for pos in (0, 3, 6, 8, 11, 14)
            for pitch in (bass + 12, bass + 19)
        )
    return roles


def paired_placements(seed: int) -> dict[str, tuple[int, int]]:
    return {"structured": (0, 4), "unstructured": (0, Random(seed).choice([1, 2, 3, 5, 6, 7]))}


def write_midi(path: Path, roles: dict[str, list[Event]], tempo: int, *, bars: int = BARS,
               programs: dict[str, int] | None = None) -> None:
    midi = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    programs = PROGRAMS if programs is None else programs
    midi.add_track().extend([MetaMessage("time_signature"), MetaMessage("set_tempo", tempo=bpm2tempo(tempo))])
    for role, events in roles.items():
        track = MidiTrack()
        midi.tracks.append(track)
        track.name = role
        channel = CHANNELS[role]
        if role in programs:
            track.append(Message("program_change", channel=channel, program=programs[role]))
        messages = []
        next_start = {}
        for event in reversed(sorted(events)):
            start = (event.bar * N_POS + event.pos) * TICKS_PER_STEP
            is_drum = role == "drums"
            pitch = class_to_gm(event.value) if is_drum else event.value
            end = start + (TICKS_PER_STEP // 2 if is_drum else event.dur * TICKS_PER_STEP)
            end = min(end, next_start.get(pitch, bars * N_POS * TICKS_PER_STEP))
            if start >= end:
                continue
            messages.extend(((start, 1, pitch), (end, 0, pitch)))
            next_start[pitch] = start
        previous = 0
        for tick, on, pitch in sorted(messages):
            track.append(Message("note_on" if on else "note_off", channel=channel,
                                 note=pitch, velocity=90 if on else 0, time=tick - previous))
            previous = tick
        track.append(MetaMessage("end_of_track", time=bars * N_POS * TICKS_PER_STEP - previous))
    midi.save(path)


def build_pair(motif_path: Path, out: Path, seed: int, tempo: int) -> dict:
    motif = load_motif(motif_path)
    # Both conditions introduce the motif in bar 1. Only the return is moved.
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "tempo_bpm": tempo, "bars": BARS, "conditions": {}}
    for name, placement in paired_placements(seed).items():
        filename = f"{name}.mid"
        roles = arrange(motif, placement)
        write_midi(out / filename, roles, tempo)
        manifest["conditions"][name] = {
            "motif_bars": [bar + 1 for bar in placement],
            "notes_by_role": {role: len(events) for role, events in roles.items()},
            "midi": filename,
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motif", type=Path, help="JSON file containing canonical_content.notes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tempo", type=int, default=120)
    args = parser.parse_args()
    if not 30 <= args.tempo <= 300:
        parser.error("--tempo must be between 30 and 300 BPM")
    try:
        build_pair(args.motif, args.out, args.seed, args.tempo)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(f"Exported a paired baseline to {args.out}")


if __name__ == "__main__":
    main()
