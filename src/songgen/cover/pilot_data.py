"""Prepare conditional arrangement examples from the verified rock pilot."""

import argparse
from collections import defaultdict, deque
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

from mido import MidiFile

from ..data.drums import gm_to_class
from ..tokens.encode import Event
from ..tokens.vocab import N_POS
from .prototype import BARS


TARGET_ROLES = ("drums", "bass", "rhythm")


def read_parts(data):
    midi = MidiFile(file=BytesIO(data))
    if midi.type == 2 or midi.ticks_per_beat < 1:
        return {}
    parts = defaultdict(list)
    for index, track in enumerate(midi.tracks):
        name = track.name.casefold()
        tick = 0
        programs = defaultdict(int)
        active = defaultdict(deque)
        for msg in track:
            tick += msg.time
            if msg.type == "time_signature" and (msg.numerator, msg.denominator) != (4, 4):
                return {}
            if msg.type == "program_change":
                programs[msg.channel] = msg.program
            if msg.type == "note_on" and msg.velocity:
                active[msg.channel, msg.note].append((tick, programs[msg.channel]))
            elif msg.type in ("note_on", "note_off") and active.get((msg.channel, msg.note)):
                start, program = active[msg.channel, msg.note].popleft()
                pos = (start * 8 + midi.ticks_per_beat) // (2 * midi.ticks_per_beat)
                dur = max(1, ((tick - start) * 8 + midi.ticks_per_beat) // (2 * midi.ticks_per_beat))
                parts[index, msg.channel, program, name].append((pos, msg.note, dur))
    return parts


def choose_roles(parts, *, require_drums=True):
    pitched = [part for part in parts if part[1] != 9]
    guitars = [part for part in pitched if 24 <= part[2] <= 31]
    basses = [part for part in pitched if 32 <= part[2] <= 39]
    drums = [part for part in parts if part[1] == 9]
    if not (guitars and basses) or (require_drums and not drums):
        return None
    melodic = [part for part in pitched if part not in basses and
               (part not in guitars or len(guitars) > 1) and len(parts[part]) >= 16]
    if not melodic:
        return None
    lead = max(melodic, key=lambda part: (
        any(label in part[3] for label in ("lead", "vocal", "melod", "solo", "voice")),
        len({n[0] for n in parts[part]}) / len(parts[part]), len(parts[part]),
    ))
    rhythm = max((part for part in guitars if part != lead), key=lambda part: len(parts[part]))
    bass = max(basses, key=lambda part: len(parts[part]))
    return {"lead": parts[lead], "rhythm": parts[rhythm], "bass": parts[bass],
            "drums": [note for part in drums for note in parts[part]]}


def events_in(notes, start, stop, drum=False):
    return sorted(
        Event(*divmod(pos - start, N_POS), gm_to_class(pitch) if drum else pitch, min(dur, stop - pos))
        for pos, pitch, dur in notes if start <= pos < stop
    )


def make_windows(data, track_id, seed):
    parts = choose_roles(read_parts(data))
    if parts is None:
        return
    width = BARS * N_POS
    final = max(pos for notes in parts.values() for pos, _, _ in notes)
    digest = sha256(f"{seed}:{track_id}".encode()).digest()
    windows = []
    for start in range(0, final - (BARS - 1) * N_POS + 1, width):
        stop = start + width
        tracks = {role: events_in(notes, start, stop, role == "drums") for role, notes in parts.items()}
        if any(len(tracks[role]) < 8 for role in TARGET_ROLES):
            continue
        # Select two melodic bars and retain one pitch per onset, matching a sparse lead prompt.
        by_bar = defaultdict(dict)
        for note in tracks["lead"]:
            old = by_bar[note.bar].get(note.pos)
            if old is None or note.value > old.value:
                by_bar[note.bar][note.pos] = note._replace(dur=min(note.dur, N_POS - note.pos))
        eligible = [bar for bar, notes in by_bar.items() if len(notes) >= 3]
        if len(eligible) < 2:
            continue
        chosen = sorted(eligible, key=lambda bar: sha256(digest + f":{start}:{bar}".encode()).digest())[:2]
        tracks["lead"] = sorted(note for bar in chosen for note in by_bar[bar].values())
        windows.append({"track_id": track_id, "start_bar": start // N_POS, "roles": tracks})
    yield from windows[:12]  # Keep long songs from dominating the pilot.


def prepare(archive_path, report_path, destination, seed):
    report = json.loads(report_path.read_bytes())
    selected = {row["archive_member"]: row for row in report["tracks"] if "sha256" in row and "duplicate_of" not in row}
    by_track = {}
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            if member.name not in selected or not member.isfile():
                continue
            row = selected.pop(member.name)
            with archive.extractfile(member) as stream:
                data = stream.read()
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Archive data differs from the pilot report: {member.name}")
            windows = list(make_windows(data, row["msd_track_id"], seed))
            if windows:
                by_track[row["msd_track_id"]] = windows
            if not selected:
                break
    if selected:
        raise ValueError(f"{len(selected)} selected archive members were missing")
    ordered = sorted(by_track, key=lambda track: sha256(f"split:{seed}:{track}".encode()).digest())
    if len(ordered) < 5:
        raise ValueError("Need at least five usable tracks for this pilot")
    count_val = max(2, round(len(ordered) * 0.2))
    val_tracks = set(ordered[:count_val])
    examples = [dict(window, split="val" if track in val_tracks else "train")
                for track in ordered for window in by_track[track]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(examples, separators=(",", ":")), encoding="utf-8")
    print(f"{len(examples)} windows from {len(ordered)} MSD track IDs ({count_val} validation IDs)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("rock_pilot_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.rock_pilot_report, args.output, args.seed)


if __name__ == "__main__":
    main()
