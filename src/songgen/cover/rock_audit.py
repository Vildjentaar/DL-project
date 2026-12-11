"""Join LMD-matched and Tagtraum CD2C and audit a reproducible sample."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from zipfile import ZipFile, BadZipFile

from .inspect_midi import inspect_midi_bytes, repeated_motifs


TRACK_ID = re.compile(r"TR[A-Z0-9]{16}")


def genre_ids(path, genre):
    with ZipFile(path) as archive:
        entries = [name for name in archive.namelist() if PurePosixPath(name).name == "msd_tagtraum_cd2c.cls"]
        if len(entries) != 1:
            raise ValueError("Expected one msd_tagtraum_cd2c.cls entry in the Tagtraum CD2C ZIP")
        with archive.open(entries[0]) as labels:
            track_ids = set()
            for line in labels:
                line = line.decode("utf-8-sig").strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split(maxsplit=1)
                if len(fields) == 2 and TRACK_ID.fullmatch(fields[0]) and fields[1].casefold() == genre.casefold():
                    track_ids.add(fields[0])
    return track_ids


def matching_members(path, track_ids):
    matches = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            track_id = name.parent.name
            if name.suffix.lower() not in {".mid", ".midi"} or track_id not in track_ids:
                continue
            # Select one stable edition per track ID without relying on archive order.
            earlier = matches.get(track_id)
            if earlier is None or member.name < earlier:
                matches[track_id] = member.name
    return matches


def summarize_midi(data):
    report, onsets = inspect_midi_bytes(data)
    ticks = report["ticks_per_beat"]
    excerpt_end = 32 * ticks
    roles = set()
    for track in report["tracks"]:
        for channel in track["channels"]:
            programs = channel["programs_on_track"]
            if channel["drums"]:
                roles.add("drums")
            if any(24 <= program <= 31 for program in programs):
                roles.add("guitar")
            if any(32 <= program <= 39 for program in programs):
                roles.add("bass")

    is_four_four = all(event["meter"] == "4/4" for event in report["meter_events"]
                       if event["tick"] < excerpt_end)
    result = {"sha256": report["sha256"], "is_four_four_in_first_eight_bars": is_four_four,
              "notes_reach_eighth_bar": report["last_note_event_tick"] >= 28 * ticks,
              "file_role_hints": sorted(roles), "motif_candidate": None}
    if not (is_four_four and result["notes_reach_eighth_bar"]):
        return result

    for (track, channel), notes in onsets.items():
        if channel == 9:
            continue
        track_report = report["tracks"][track]
        channel_report = next(item for item in track_report["channels"] if item["channel"] == channel)
        candidates = repeated_motifs([(tick, pitch) for tick, pitch in notes if tick < excerpt_end], ticks, 4)
        for motif in candidates:
            occurrences = motif["occurrences"]
            bars = sorted({occurrence["start_tick"] // (4 * ticks) + 1 for occurrence in occurrences})
            if len(bars) < 2:
                continue
            best = result["motif_candidate"]
            if best is None or len(bars) > len(best["start_bars"]):
                result["motif_candidate"] = {"track": track, "track_name": track_report["name"], "channel": channel,
                                             "programs_on_track": channel_report["programs_on_track"],
                                             "start_bars": bars, **motif}
    return result


def audit_selected(path, selected):
    remaining = {member: track_id for track_id, member in selected.items()}
    rows = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if member.name not in remaining or not member.isfile():
                continue
            track_id = remaining.pop(member.name)
            row = {"msd_track_id": track_id, "archive_member": member.name}
            try:
                with archive.extractfile(member) as stream:
                    row.update(summarize_midi(stream.read()))
            except (OSError, ValueError, EOFError, IndexError, KeyError) as error:
                row["error"] = f"{type(error).__name__}: {error}"
            rows[track_id] = row
            if not remaining:
                break
    if remaining:
        raise ValueError("MIDI archive changed between indexing and reading")

    seen = {}
    for track_id in selected:
        row = rows[track_id]
        if "sha256" in row:
            first = seen.setdefault(row["sha256"], track_id)
            if track_id != first:
                row["duplicate_of"] = first
    return [rows[track_id] for track_id in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lmd_matched", type=Path)
    parser.add_argument("tagtraum_cd2c", type=Path)
    parser.add_argument("--genre", default="Rock")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    try:
        track_ids = genre_ids(args.tagtraum_cd2c, args.genre)
        matches = matching_members(args.lmd_matched, track_ids) if track_ids else {}
        if not matches:
            raise ValueError(f"No LMD-matched track IDs found for genre {args.genre!r}")
        ordered_ids = sorted(matches, key=lambda track_id: sha256(f"{args.seed}:{track_id}".encode()).digest())
        rows = audit_selected(args.lmd_matched, {track_id: matches[track_id] for track_id in ordered_ids[:args.limit]})
        valid = [row for row in rows if "sha256" in row and "duplicate_of" not in row]
        roles = Counter(role for row in valid for role in row["file_role_hints"])
        result = {"genre": args.genre, "seed": args.seed, "tagged_ids": len(track_ids),
                  "matched_ids": len(matches), "sampled_ids": len(rows), "unique_readable_files": len(valid),
                  "parse_errors": sum("error" in row for row in rows),
                  "exact_duplicates": sum("duplicate_of" in row for row in rows),
                  "role_counts": dict(roles),
                  "files_with_all_three_roles": sum(len(row["file_role_hints"]) == 3 for row in valid),
                  "four_four_reach_eighth_bar": sum(row["is_four_four_in_first_eight_bars"] and row["notes_reach_eighth_bar"] for row in valid),
                  "files_with_motif_candidate": sum(row["motif_candidate"] is not None for row in valid),
                  "files_with_roles_and_motif": sum(len(row["file_role_hints"]) == 3 and row["motif_candidate"] is not None for row in valid),
                  "tracks": rows}
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, EOFError, BadZipFile, tarfile.TarError) as error:
        parser.error(str(error))
    print(f"Audited {len(rows)} track IDs. Report: {args.output}")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
