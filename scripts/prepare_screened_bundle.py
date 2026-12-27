"""Verify the fast subset and restore its source-reference MIDI windows."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

from mido import Message, MetaMessage, MidiFile

from score_screened_midi import CONDITIONS, score_case


def restore_reference(source, target, first_bar, bars):
    original = MidiFile(source)
    length = bars * 4 * original.ticks_per_beat
    start = (first_bar - 1) * 4 * original.ticks_per_beat
    end = start + length
    cropped = MidiFile(ticks_per_beat=original.ticks_per_beat)
    cropped.add_track().append(MetaMessage("time_signature", numerator=4, denominator=4))
    guitar_tracks = []
    channels = set()
    for track in original.tracks:
        programs, active, events = defaultdict(int), defaultdict(deque), defaultdict(list)
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "program_change":
                programs[message.channel] = message.program
                continue
            if message.type not in ("note_on", "note_off"):
                continue
            channel, pitch = message.channel, message.note
            key = channel, pitch
            if message.type == "note_on" and message.velocity:
                active[key].append((tick, programs[channel], message.velocity))
            elif active[key]:
                onset, program, velocity = active[key].popleft()
                if start <= onset < end and tick > onset:
                    events[channel, program].extend(
                        [(onset - start, True, pitch, velocity), (min(tick, end) - start, False, pitch, 0)]
                    )
        for (channel, program), rows in sorted(events.items()):
            channels.add(channel)
            if channel != 9 and 24 <= program <= 31:
                guitar_tracks.append(len(cropped.tracks))
            output = cropped.add_track(track.name)
            if channel != 9:
                output.append(Message("program_change", channel=channel, program=program))
            last = 0
            for step, on, pitch, velocity in sorted(rows):
                output.append(Message("note_on" if on else "note_off", channel=channel, note=pitch,
                                      velocity=velocity, time=step - last))
                last = step
            output.append(MetaMessage("end_of_track", time=length - last))
    cropped.save(target)
    return guitar_tracks, sorted(channels)


def generated_spec(path):
    midi = MidiFile(path)
    tracks = [i for i, track in enumerate(midi.tracks) if track.name.casefold() == "rhythm"
              and any(msg.type == "note_on" and msg.velocity for msg in track)]
    return {"midi": str(path), "lead_tracks": [], "riff_tracks": tracks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    bundle, out = args.bundle.resolve(), args.out.resolve()
    delivered = bundle / "screened_eval"
    with (bundle / "screened_population_70.csv").open(encoding="utf-8-sig", newline="") as f:
        population = list(csv.DictReader(f))
    approved = {row["group_key_v2"]: row for row in population}
    report = json.loads((delivered / "report.json").read_text(encoding="utf-8-sig"))
    motifs = json.loads((delivered / "motif_positions.json").read_text(encoding="utf-8-sig"))
    records = {row["group_key"]: row for row in report["records"]}
    selected = report["fast_subset"]["selected"]
    keys = [motif["group_key"] for motif in motifs]
    if len(population) != 70 or len(approved) != 70 or len(motifs) != 6 or len(records) != 6:
        raise ValueError("Unexpected approved population or fast subset size")
    if len(set(selected)) != 6 or set(keys) != set(selected) or set(records) != set(selected):
        raise ValueError("Motif file and report disagree on fast subset identities")
    if Counter(row["partition"] for row in population) != report["screened_population"]["screened_by_partition"]:
        raise ValueError("Population partitions disagree with report")
    out.mkdir(parents=True, exist_ok=True)
    cases, rows = [], []
    for motif in motifs:
        group = motif["group_key"]
        record = records[group]
        bars, start = motif["window_bars"], motif["window_start_bar_one_based"]
        if (approved[group]["partition"] != motif["partition"] or
                record["window"] != {"bars": bars, "start_bar": start} or
                record["motif"]["digest"] != motif["signature_digest"] or
                record["motif"]["source_note_ids"] != motif["source_note_ids"]):
            raise ValueError(f"{group}: inconsistent partition, window or motif metadata")
        base = group.replace(":", "_")
        source = delivered / "midi" / f"{base}.source.mid"
        reference = out / f"{base}.reference_restored.mid"
        guitar, channels = restore_reference(source, reference, start, bars)
        case = {"id": group, "bars": bars,
                "motif_spans": [[16*(bar-1), 16*bar] for bar in motif["motif_occurrence_bars_one_based"]],
                "reference": {"midi": str(reference), "lead_tracks": [], "riff_tracks": guitar}}
        for name in CONDITIONS[1:]:
            path = delivered / "midi" / Path(motif["midi"][name]["midi"]).name
            case[name] = generated_spec(path)
        cases.append(case)
        rows.append({**score_case(out, case), "artist": motif["artist"], "title": motif["title"],
                     "partition": motif["partition"], "restored_source_channels": channels})
    (out / "paired_inputs.json").write_text(json.dumps({"approved_group_ids": list(approved), "cases": cases},
                                                      indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "paired_scores.json").write_text(json.dumps({"groups_scored": len(rows), "cases": rows},
                                                      indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
