"""Arrange a MIDI melody with a learned shared harmony and band groove plan."""

import argparse
from math import ceil
import json
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np
import torch

from ..data.drums import CLASS_INDEX
from ..tokens.encode import Event
from .band_plan import CHORD_STEPS, CHORDS, DRUM_ROLES, QUALITY, SLOTS, STEPS, STYLES, melody_features, monophonic, smooth_chords
from .band_train import BandPlanner
from .character import decode_joint_attacks, load_character_adapter, preserve_midi_expression, silent_slots, source_harmony, source_profile
from .pilot_data import choose_roles, read_parts
from .prototype import PROGRAMS, write_midi


PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def select_lead_key(parts, track):
    candidates = [part for part in parts if part[1] != 9 and not 32 <= part[2] <= 39]
    chosen = choose_roles(parts) if track is None else None
    if track is not None:
        candidates = [part for part in candidates if part[0] == track]
    if not candidates:
        raise ValueError("Expected a 4/4 MIDI with a pitched melody on the selected track")
    if chosen:
        return next(key for key in candidates if parts[key] is chosen["lead"])
    return max(candidates, key=lambda k: (
        any(label in k[3] for label in ("lead", "vocal", "melod", "solo", "voice")),
        len({n[0] for n in parts[k]}) / len(parts[k]), len(parts[k])
    ))


def select_lead(path, track):
    parts = read_parts(path.read_bytes())
    return monophonic(parts[select_lead_key(parts, track)])


def events(pos, pitch, duration):
    return Event(*divmod(pos, 16), pitch, duration)


@torch.inference_mode()
def plan(model, notes, bars, style="unknown", *, adapter=None, profile=None):
    width = SLOTS * STEPS
    features = []
    slots = bars * 16 // STEPS
    if model.conditioned:
        last = max(0, slots - SLOTS)
        offsets = sorted(set(range(0, last + 1, SLOTS // 2)) | {last})
    else:
        offsets = range(0, slots, SLOTS)
    for offset_slot in offsets:
        offset = offset_slot * STEPS
        # Include a note held across an eight-bar phrase boundary in the next phrase's context.
        window = [(max(0, pos-offset), pitch, min(pos+duration, offset+width)-max(pos, offset))
                  for pos, pitch, duration in notes if pos < offset+width and pos+duration > offset]
        features.append(melody_features(window))
    tags = torch.full((len(features),), STYLES[style], dtype=torch.long)
    chord, rhythm = model(torch.from_numpy(np.stack(features)), tags)
    joint = None
    if adapter is not None:
        profiles = [profile[np.minimum(np.arange(SLOTS) + offset, slots - 1)] for offset in offsets]
        controls = torch.from_numpy(np.stack(profiles))
        if hasattr(adapter, "joint_logits"):
            joint = adapter.joint_logits(rhythm, controls, tags).softmax(-1).numpy()
            rhythm = adapter.reference(rhythm, controls, tags)
        else:
            rhythm = adapter(rhythm, controls, tags)
    harmonic = np.zeros((slots, 36), dtype=np.float32)
    groove = np.zeros((slots, 5, STEPS), dtype=np.float32)
    weights = np.zeros(slots, dtype=np.float32)
    combinations = np.zeros((slots, STEPS, 32), dtype=np.float32) if joint is not None else None
    center = 1 + np.minimum(np.arange(SLOTS), np.arange(SLOTS)[::-1])
    for index, (offset, chord_window, rhythm_window) in enumerate(zip(
            offsets, chord.log_softmax(-1).numpy(), rhythm.sigmoid().numpy())):
        count = min(SLOTS, slots - offset)
        target = slice(offset, offset + count)
        weight = center[:count]
        harmonic[target] += chord_window[:count] * weight[:, None]
        groove[target] += rhythm_window[:count] * weight[:, None, None]
        if combinations is not None:
            combinations[target] += joint[index, :count] * weight[:, None, None]
        weights[target] += weight
    harmonic /= weights[:, None]
    groove /= weights[:, None, None]
    if combinations is not None:
        patterns = adapter.patterns.numpy()
        thresholds = np.asarray(model.groove_thresholds or [0.5] * 5)
        budgets = (groove >= thresholds[None, :, None]).sum(axis=(1, 2))
        groove = decode_joint_attacks(np.log(np.maximum(combinations, 1e-10)), patterns, budgets)
    return smooth_chords(harmonic), groove


def positions(probs, threshold, mandatory=()):
    return sorted({step for step, probability in enumerate(probs) if probability >= threshold} | set(mandatory))


def arrange(notes, harmony, groove, style, thresholds=None, *, source_chords=None, rests=(),
            riff_slots=(), bass_attack_table=None):
    result = {"lead": [events(*note) for note in notes], "bass": [], "rhythm": [], "drums": []}
    for slot, (chord, pattern) in enumerate(zip(harmony, groove)):
        if slot in rests:
            continue
        start = slot * STEPS
        root, quality = CHORDS[chord]
        original = source_chords[slot] if source_chords is not None else None
        bass_root = original.bass if original else root
        bass = 28 + (bass_root - 28) % 12
        guitar = 40 + (root - 40) % 12
        accent = slot % 2 == 0
        ending = slot == len(harmony) - 1
        if thresholds is not None:
            change = slot == 0 or slot - 1 in rests or harmony[slot] != harmony[slot - 1]
            if slot and source_chords is not None:
                change = change or original != source_chords[slot - 1]
            anchors = (0,) if change else ()
            bass_steps = positions(pattern[0], thresholds[0], anchors)
            guitar_steps = positions(pattern[1], thresholds[1], () if slot in riff_slots else anchors)
            durations = 2 if style == "metal" else 4
            voicing = (0, 7, 12) if style == "metal" else CHORD_STEPS[quality]
            hat_steps = ()
        elif style == "metal":
            bass_steps = positions(pattern[0], 0.24, (0, 2, 4, 6))
            guitar_steps = positions(pattern[1], 0.24, (0, 2, 4, 6))
            durations = 1
            voicing = (0, 7, 12)
            hat_steps = (0, 2, 4, 6)
        else:
            bass_steps = positions(pattern[0], 0.36, (0,))
            guitar_steps = positions(pattern[1], 0.36, (0,))
            durations = 3
            voicing = CHORD_STEPS[quality]
            hat_steps = (0, 4)
        if original is not None:
            voicing = original.tones
            if style == "metal" and len(voicing) < 4:
                voicing = (*voicing, 12)
        if ending:
            guitar_steps = [0]
            durations = STEPS
        use_tab_bass = (thresholds is not None and bass_attack_table is not None
                        and slot in riff_slots and bool(bass_steps) and bool(guitar_steps))
        if use_tab_bass:
            # Estimate how many attacks belong in the phrase from paired tabs.
            # Preserve harmonic anchors and avoid increasing the original density.
            current = set(guitar_steps)
            previous = set()
            if slot > 0 and slot % 2:
                previous = {s-STEPS for s in positions(groove[slot-1, 1], thresholds[1])}
            probabilities = {
                step: bass_attack_table[(slot % 2)*STEPS+step][
                    int(step in current)+2*int(step-1 in (current | previous))]
                for step in range(STEPS)
            }
            budget = int(np.clip(round(sum(probabilities.values())), min(2, len(bass_steps)), len(bass_steps)))
            ranked = sorted((step for step in probabilities if step not in anchors),
                            key=lambda step: (-(probabilities[step]+0.10*(step in bass_steps)), step))
            bass_steps = sorted((*anchors, *ranked[:budget-len(anchors)]))
        for stream, pitches, starts in (("bass", (bass,), bass_steps),
                                        ("rhythm", tuple(guitar + pitch for pitch in voicing), guitar_steps)):
            for index, step in enumerate(starts):
                end = starts[index + 1] if index + 1 < len(starts) else STEPS
                gate = max(4, durations) if stream == "bass" and use_tab_bass else durations
                result[stream].extend(events(start + step, pitch, min(end - step, gate)) for pitch in pitches)
        for row, drum in enumerate(DRUM_ROLES, 2):
            if thresholds is not None:
                mandatory = (0,) if row == 2 and slot == 0 else ()
                threshold = thresholds[row]
            else:
                mandatory = (0,) if row == 2 and accent else (4,) if row == 3 else hat_steps if row == 4 else ()
                threshold = 0.37
            steps = positions(pattern[row], threshold, mandatory)
            result["drums"].extend(events(start + step, drum, 0) for step in steps)
        if slot % 8 == 0 or ending:
            result["drums"].append(events(start, CLASS_INDEX["crash"], 0))
    return result


def load_planner(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BandPlanner(state["width"], conditioned=state.get("conditioned", False))
    model.load_state_dict(state["state_dict"])
    model.groove_thresholds = state.get("groove_thresholds", [0.36] * 5 if model.conditioned else None)
    return model.eval()


def write_cover(path, model, notes, bars, tempo, style):
    harmony, groove = plan(model, notes, bars, style)
    role_events = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds)
    path.parent.mkdir(parents=True, exist_ok=True)
    programs = {**PROGRAMS, "rhythm": 30 if style == "metal" else 29}
    write_midi(path, role_events, tempo, bars=bars, programs=programs)
    return {"style": style, "tempo": tempo, "bars": bars, "learned_groove": model.conditioned,
            "notes_by_role": {role: len(role_notes) for role, role_notes in role_events.items()},
            "chords": [f"{PITCH_NAMES[root]} {QUALITY[quality]}" for root, quality in (CHORDS[k] for k in harmony)]}


def write_character_cover(path, model, adapter, source, parts, lead_key, notes, bars, tempo, style,
                          *, tempo_override=None, use_markers=True, energy_profile=None, performance=False,
                          guitar_expression=None, riff_model=None, vibrato_profile=None,
                          bass_attack_table=None, tab_sequence=None, phrase_guitar=None,
                          motif_continuation=None):
    slots = bars * 16 // STEPS
    profile = source_profile(parts, notes, slots, source, lead_key)
    if energy_profile is not None:
        if energy_profile.shape != profile.shape:
            raise ValueError("Source audio activity must match the arrangement grid")
        profile = (0.55 * energy_profile + 0.45 * profile).astype(np.float32)
    observed = source_harmony(source, parts, lead_key, slots, use_markers=use_markers)
    harmony, groove = plan(model, notes, bars, style, adapter=adapter, profile=profile)
    for slot, chord in enumerate(observed):
        if chord:
            harmony[slot] = chord.planner_id
    rests = silent_slots(parts, slots)
    repeated = []
    riff_slots = set()
    if performance:
        from .performance import repeat_riff_patterns
        if riff_model is not None and model.groove_thresholds is not None:
            from .riff import PHRASE_SLOTS, apply_riff

            groove, repeated = apply_riff(riff_model, notes, harmony, groove, profile, rests,
                                          style, model.groove_thresholds)
            for entry in repeated:
                for bar in (entry["bar"], entry["returns_to_bar"]):
                    first = (bar-1)*2
                    riff_slots.update(range(first, first+PHRASE_SLOTS))
        if not riff_slots:
            groove, repeated = repeat_riff_patterns(notes, harmony, profile, groove, rests)
    roles = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds,
                    source_chords=observed, rests=rests, riff_slots=riff_slots)
    guitar_bass_slots = 0
    bass_attacks_removed = 0
    if riff_slots and bass_attack_table is not None:
        adapted = arrange(notes, harmony, groove, style, thresholds=model.groove_thresholds,
                          source_chords=observed, rests=rests, riff_slots=riff_slots,
                          bass_attack_table=bass_attack_table)
        original_attacks = {(event.bar, event.pos) for event in roles["bass"]}
        revised_attacks = {(event.bar, event.pos) for event in adapted["bass"]}
        guitar_bass_slots = len(revised_attacks-original_attacks)
        bass_attacks_removed = len(original_attacks-revised_attacks)
        roles = adapted
    if performance:
        from .performance import accent_transitions

        roles["drums"], transitions = accent_transitions(roles["drums"], profile, repeated, rests)
    programs = {**PROGRAMS, "rhythm": 30 if style == "metal" else 29}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_midi(path, roles, tempo, bars=bars, programs=programs)
    preserve_midi_expression(path, source, lead_key, bars, profile, tempo_override)
    metadata = {"style": style, "tempo": tempo, "bars": bars,
            "notes_by_role": {role: len(events) for role, events in roles.items()},
            "bass_attacks_retimed": guitar_bass_slots,
            "bass_attacks_removed": bass_attacks_removed,
            "harmony": [{"root": chord.root, "intervals": chord.tones, "bass": chord.bass, "source": chord.origin}
                        if chord else {"root": CHORDS[harmony[i]][0], "intervals": CHORD_STEPS[CHORDS[harmony[i]][1]],
                                       "bass": CHORDS[harmony[i]][0], "source": "model"}
                        for i, chord in enumerate(observed)],
            "bar_activity": profile[::2, 0].tolist()}
    if performance:
        from .performance import produce_guitars

        metadata["riff_returns"] = repeated
        metadata["drum_transitions"] = transitions
        metadata["guitar_performance"] = produce_guitars(path, metadata["harmony"], style, bars,
                                                        notes, profile, rests, guitar_expression,
                                                        riff_slots=riff_slots, riff_returns=repeated,
                                                        vibrato_profile=vibrato_profile, tab_sequence=tab_sequence,
                                                        phrase_guitar=phrase_guitar,
                                                        motif_continuation=motif_continuation)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--style", choices=("rock", "metal"), default="rock")
    parser.add_argument("--lead-track", type=int, help="Zero-based MIDI track index")
    parser.add_argument("--bars", type=int, help="Optional maximum number of four-beat bars")
    parser.add_argument("--tempo", type=int)
    parser.add_argument("--character-checkpoint", type=Path, help="Use the source-conditioned rhythm adapter")
    parser.add_argument("--ignore-chord-markers", action="store_true", help="Estimate harmony from source notes")
    parser.add_argument("--performance", action="store_true", help="Shape riff returns and guitar articulations")
    args = parser.parse_args()
    if args.bars is not None and args.bars < 1:
        parser.error("--bars must be positive")
    parts = read_parts(args.midi.read_bytes())
    lead_key = select_lead_key(parts, args.lead_track)
    notes = monophonic(parts[lead_key])
    extent = notes if args.character_checkpoint is None else [event for track in parts.values() for event in track]
    bars = ceil(max(pos + duration for pos, _, duration in extent) / 16)
    if args.bars is not None:
        bars = min(args.bars, bars)
        notes = [(pos, pitch, min(duration, bars*16-pos)) for pos, pitch, duration in notes if pos < bars*16]
    if not notes:
        parser.error("The requested excerpt contains no melody notes")
    source = MidiFile(args.midi)
    tempo = args.tempo if args.tempo is not None else next(
        (round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
    if not 30 <= tempo <= 300:
        parser.error("Tempo must be between 30 and 300 BPM")
    model = load_planner(args.checkpoint)
    if args.character_checkpoint is None:
        if args.performance:
            parser.error("--performance requires --character-checkpoint")
        metadata = write_cover(args.out, model, notes, bars, tempo, args.style)
    else:
        adapter = load_character_adapter(args.character_checkpoint)
        metadata = write_character_cover(args.out, model, adapter, source, parts, lead_key,
                                         notes, bars, tempo, args.style, tempo_override=args.tempo,
                                         use_markers=not args.ignore_chord_markers, performance=args.performance)
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"{args.out}: {bars} bars, {metadata['notes_by_role']}")


if __name__ == "__main__":
    main()
