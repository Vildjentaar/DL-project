"""Measure source character on the reserved POP909-CL songs and export a MIDI demo."""

import argparse
from collections import Counter
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from mido import Message, MetaMessage, MidiFile, bpm2tempo
import numpy as np
import torch

from songgen.cover.band_cover import arrange, load_planner, plan, select_lead_key, write_character_cover, write_cover
from songgen.cover.band_plan import CHORDS, monophonic
from songgen.cover.character import load_character_adapter, silent_slots, source_harmony, source_profile, track_pitch_events
from songgen.cover.pilot_data import read_parts


def correlation(x, y):
    if len(x) < 4 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def emitted_density(notes, ids, groove, style, thresholds, bars, chords=None, rests=()):
    roles = arrange(notes, ids, groove, style, thresholds, source_chords=chords, rests=rests)
    # Count actual generated attacks, including quiet bars and without counting chord tones twice.
    counts = np.zeros(bars, dtype=np.float32)
    for role in ("bass", "rhythm", "drums"):
        for bar, _ in {(event.bar, event.pos) for event in roles[role]}:
            counts[bar] += 1
    return counts


def mode(chord):
    return 1 if 3 in chord.tones else 0 if 4 in chord.tones else 2


def evaluate(archive_path, split, model, adapter):
    tally = Counter()
    correlations = {f"{style}_{variant}": [] for style in ("rock", "metal")
                    for variant in ("v4", "harmony_only", "conditioned")}
    coverage = Counter()
    with ZipFile(archive_path) as archive:
        for name in split["test"]:
            raw = archive.read(name)
            parts = read_parts(raw)
            source = MidiFile(file=BytesIO(raw))
            key = select_lead_key(parts, next(k[0] for k in parts if k[-1] == "melody"))
            lead = monophonic(parts[key])
            bars = ceil(max(pos + dur for track in parts.values() for pos, _, dur in track) / 16)
            slots = bars * 2
            profile = source_profile(parts, lead, slots, source, key)
            rests = silent_slots(parts, slots)
            inferred = source_harmony(source, parts, key, slots, use_markers=False)
            truth = source_harmony(source, parts, key, slots)
            for style in ("rock", "metal"):
                old_ids, old_groove = plan(model, lead, bars, style)
                new_ids, new_groove = plan(model, lead, bars, style, adapter=adapter, profile=profile)
                for i, evidence in enumerate(inferred):
                    if evidence:
                        new_ids[i] = evidence.planner_id
                for label, ids, groove, chords in (("v4", old_ids, old_groove, None),
                                                   ("harmony_only", new_ids, old_groove, inferred),
                                                   ("conditioned", new_ids, new_groove, inferred)):
                    attacks = emitted_density(lead, ids, groove, style, model.groove_thresholds,
                                              bars, chords, rests if chords is not None else ())
                    value = correlation(profile[::2, 0], attacks)
                    if value is not None:
                        correlations[f"{style}_{label}"].append(value)
                if style == "metal":
                    for i, chord in enumerate(truth):
                        # Marker fallbacks and note inference are deliberately not reference labels.
                        if chord is None or chord.origin != "marker":
                            continue
                        tally["reference_slots"] += 1
                        coverage["inferred_reference_slots"] += inferred[i] is not None
                        reference_mode = mode(chord)
                        tally["major_minor_reference_slots"] += reference_mode != 2
                        for name, ids in (("v4", old_ids), ("conditioned", new_ids)):
                            root, quality = CHORDS[ids[i]]
                            tally[f"{name}_root"] += root == chord.root
                            if reference_mode != 2:
                                tally[f"{name}_root_and_quality"] += (root, quality) == (chord.root, reference_mode)
    return {
        "test_songs": len(split["test"]), "marker_slots": tally["reference_slots"],
        "major_minor_slots": tally["major_minor_reference_slots"],
        "note_based_harmony_covered_marker_slots": coverage["inferred_reference_slots"],
        "harmony_without_marker_input": {
            name: {"root_accuracy": tally[f"{name}_root"] / tally["reference_slots"],
                   "major_minor_root_and_quality_accuracy": tally[f"{name}_root_and_quality"] /
                   tally["major_minor_reference_slots"]}
            for name in ("v4", "conditioned")},
        "mean_within_song_bar_activity_correlation": {
            name: {"correlation": float(np.mean(values)), "songs": len(values)}
            for name, values in correlations.items() if values},
    }


def make_demo(path):
    midi = MidiFile(ticks_per_beat=480)
    timeline = midi.add_track()
    timeline.extend((MetaMessage("time_signature"), MetaMessage("key_signature", key="Dm")))
    for bar, chord in enumerate(("D:m7", "Bb:M7", "G:m7", "A:7") * 3):
        if bar in (0, 4, 8):
            timeline.append(MetaMessage("set_tempo", tempo=bpm2tempo(90 if bar != 4 else 118),
                                        time=0 if bar == 0 else 1920))
        timeline.append(MetaMessage("marker", text=chord, time=0 if bar % 4 == 0 else 1920))
    pitch_groups = ((62, 65, 69, 72), (58, 62, 65, 69), (55, 58, 62, 65), (57, 61, 64, 67))
    for name, channel, program in (("melody", 0, 0), ("keys", 1, 0), ("bass", 3, 33), ("drums", 9, 0)):
        track = midi.add_track(name)
        track.append(Message("program_change", channel=channel, program=program))
        events = []
        for bar in range(12):
            tones = pitch_groups[bar % 4]
            loud = 4 <= bar < 8
            if name == "melody":
                notes = [(20 + 480*i + (15 if i % 2 else 0), tones[i] + 12, 330, (103 if loud else 62) + 3*i)
                         for i in range(4)]
            elif name == "keys":
                notes = [(480*i, pitch, 350, 95 if loud else 61)
                         for i in range(4 if loud else 1) for pitch in tones]
            elif name == "bass":
                notes = [(240*i, tones[0] - 24, 160, 99 if loud else 64) for i in range(8 if loud else 2)]
            else:
                notes = [(240*i, (36, 42, 38, 42)[i % 4], 80, 110 if loud else 60)
                         for i in range(8 if loud else 1)]
            if bar == 7:
                notes = [note for note in notes if note[0] + note[2] <= 960]
            for tick, note, duration, velocity in notes:
                start = bar * 1920 + tick
                events.extend(((start, True, note, velocity), (start + duration, False, note, 0)))
        previous = 0
        for tick, on, pitch, velocity in sorted(events):
            track.append(Message("note_on" if on else "note_off", channel=channel,
                                 time=tick - previous, note=pitch, velocity=velocity))
            previous = tick
    midi.save(path)


def midi_tempos(midi):
    events = []
    for track in midi.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                events.append((tick, msg.tempo))
    return sorted(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "split", "base", "adapter", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_planner(args.base)
    adapter = load_character_adapter(args.adapter)
    demo = args.output / "kaynak.mid"
    make_demo(demo)
    source = MidiFile(demo)
    parts = read_parts(demo.read_bytes())
    key = select_lead_key(parts, 1)
    notes = monophonic(parts[key])
    write_cover(args.output / "v4_metal.mid", model, notes, 12, 90, "metal")
    for style in ("rock", "metal"):
        target = args.output / f"v6_{style}.mid"
        state = write_character_cover(target, model, adapter, source, parts, key, notes, 12, 90, style)
        generated = MidiFile(target)
        rendered_parts = read_parts(target.read_bytes())
        rendered_key = next(k for k in rendered_parts if k[-1] == "lead")
        assert sorted(track_pitch_events(source, key)) == sorted(track_pitch_events(generated, rendered_key))
        assert midi_tempos(source) == midi_tempos(generated)
        assert all(chord["source"] == "marker" and len(chord["intervals"]) == 4 for chord in state["harmony"])
        assert [chord["root"] for chord in state["harmony"]] == [2, 2, 10, 10, 7, 7, 9, 9] * 3
        guitar = [n for part, track in rendered_parts.items() if part[-1] == "rhythm" for n in track]
        for bar, chord in enumerate(state["harmony"][::2]):
            pitches = {pitch % 12 for start, pitch, _ in guitar if start == 16 * bar}
            assert pitches == {(chord["root"] + interval) % 12 for interval in chord["intervals"]}
        assert not any(120 <= pos < 128 for track in rendered_parts.values() for pos, _, _ in track)
        assert state["notes_by_role"]["bass"] > 0 and state["notes_by_role"]["rhythm"] > 0
        (args.output / f"v6_{style}.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    report = evaluate(args.archive, json.loads(args.split.read_text(encoding="utf-8")), model, adapter)
    training_path = args.adapter.with_name("training.json")
    if training_path.is_file():
        report["adapter_training"] = json.loads(training_path.read_text(encoding="utf-8"))
    report["demo_checks"] = {"styles": ["rock", "metal"], "exact_source_lead_onsets_durations_pitches_velocities": True,
                             "exact_source_tempo_map": True, "four_tone_source_chords_retained": True,
                             "source_break_retained": True}
    (args.output / "GigaMIDI_Character_Evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
