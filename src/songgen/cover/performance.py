"""Make the rhythm guitar part playable and keep riff returns recognizable."""

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
from struct import unpack
import subprocess
from tempfile import TemporaryDirectory

from mido import Message, MetaMessage, MidiFile, MidiTrack, tick2second
import numpy as np

from ..data.drums import CLASS_INDEX
from ..tokens.encode import Event
from .character import track_pitch_events


def repeat_riff_patterns(notes, harmony, profile, groove, rests):
    """Reuse the rhythm and accents of a clear two-bar melodic return."""
    patterns = {}
    repeated = []
    groove = groove.copy()
    notes_by_phrase = defaultdict(list)
    for start, pitch, length in notes:
        notes_by_phrase[start // 32].append((start % 32, pitch, length))
    for slot in range(0, len(harmony)-3, 4):
        phrase = notes_by_phrase[slot // 4]
        if len(phrase) < 4 or any(i in rests for i in range(slot, slot+4)):
            continue
        first_pitch = phrase[0][1]
        signature = [(round(onset / 2), pitch - first_pitch) for onset, pitch, _ in phrase]
        root = int(harmony[slot]) // 3
        key = tuple(((int(harmony[i])//3-root) % 12, int(harmony[i]) % 3) for i in range(slot, slot+4))
        energy = float(profile[slot:slot+4, 0].mean())
        matches = patterns.setdefault(key, [])
        candidates = [(SequenceMatcher(None, motif, signature, autojunk=False).ratio(), previous)
                      for previous, activity, motif in matches if abs(activity-energy) <= 0.12]
        similarity, earlier = max(candidates, default=(0.0, -1))
        if similarity < 0.76:
            matches.append((slot, energy, signature))
        else:
            # Preserve the source-facing lead and the drum fill at the end of this phrase.
            groove[slot:slot+4, :2] = groove[earlier:earlier+4, :2]
            groove[slot:slot+3, 2] = groove[earlier:earlier+3, 2]
            repeated.append({"bar": slot // 2 + 1, "returns_to_bar": earlier // 2 + 1,
                             "melodic_similarity": round(similarity, 3)})
    return groove, repeated


def accent_transitions(drums, profile, repeated, rests):
    """Orchestrate existing hat attacks into short pickups before clear entries."""
    entries = {2 * (item["bar"]-1) for item in repeated}
    entries.update(slot for slot in range(2, len(profile), 2)
                   if profile[slot, 0] - profile[slot-2, 0] >= 0.085)
    prepared = list(drums)
    changes = []
    for slot in sorted(entries - rests):
        if slot == 0:
            continue
        bar = slot // 2
        fill = [i for i, note in enumerate(prepared)
                if note.bar == bar-1 and note.pos >= 12 and note.value == CLASS_INDEX["closed_hat"]][-3:]
        for index, tom in zip(reversed(fill), ("tom_low", "tom_mid", "tom_high")):
            prepared[index] = prepared[index]._replace(value=CLASS_INDEX[tom])
        crash = Event(bar, 0, CLASS_INDEX["crash"], 0)
        if crash not in prepared:
            prepared.append(crash)
        changes.append({"entry_bar": bar+1, "tom_attacks": len(fill)})
    return prepared, changes


@dataclass(frozen=True)
class Attack:
    start: int
    end: int
    pitch: int
    velocity: int
    string: int | None = None


def connected_attacks(notes, ticks):
    """Render a small same-string move through one held guitar sample."""
    ordered = sorted(notes, key=lambda note: note.start)
    attacks, bends = [], {}
    i = 0
    while i < len(ordered):
        first = ordered[i]
        next_note = ordered[i+1] if i+1 < len(ordered) else None
        eligible = (next_note is not None and first.string is not None and first.string == next_note.string
                    and 0 < abs(next_note.pitch-first.pitch) <= 2
                    and first.start < next_note.start <= first.start+ticks
                    and 0 <= next_note.start-first.end <= max(1, ticks//5)
                    and next_note.end > next_note.start)
        if eligible:
            end = next_note.end
            glide = max(1, min(ticks//10, (end-next_note.start)//3))
            target = int(np.clip((next_note.pitch-first.pitch)*4096, -8192, 8191))
            attacks.append(Attack(first.start, end, first.pitch, first.velocity, first.string))
            bends[first.start] = [(first.start, 0), (next_note.start, 0),
                                  (next_note.start+glide, target), (end, 0)]
            i += 2
        else:
            attacks.append(first)
            i += 1
    return attacks, bends


def performance_track(name, channel, program, pan, notes, limit, *, expression_ticks=0,
                      vibrato_cycles=3.5, vibrato_depth=420, pitch_curves=None):
    track = MidiTrack()
    track.name = name
    track.append(Message("program_change", channel=channel, program=program))
    track.append(Message("control_change", channel=channel, control=10, value=pan))
    bends = {}
    if expression_ticks and pitch_curves is None:
        notes, bends = connected_attacks(notes, expression_ticks)
    events = []
    active_end = {}
    # End each pitch before the next attack on the same track.
    for note in sorted(notes, key=lambda n: (n.start, n.pitch), reverse=True):
        end = min(note.end, limit, active_end.get(note.pitch, limit))
        if end > note.start:
            events.extend(((note.start, 1, note.pitch, note.velocity), (end, 0, note.pitch, 0)))
            active_end[note.pitch] = note.start
    timeline = [(tick, 2 if on else 0, Message("note_on" if on else "note_off",
                 channel=channel, note=pitch, velocity=velocity)) for tick, on, pitch, velocity in events]
    if expression_ticks:
        # A new pick starts near concert pitch. Closely spaced notes can approach
        # the target from the preceding pitch, like a short slide on one string.
        ordered = sorted(notes, key=lambda n: n.start)
        previous = None
        for i, note in enumerate(ordered):
            span = note.end - note.start
            interval = note.pitch-previous.pitch if previous else 0
            connected = previous is not None and 0 <= note.start-previous.end <= expression_ticks//4
            same_string = previous is None or note.string is None or previous.string == note.string
            slide = -int(1150*interval) if connected and same_string and 0 < abs(interval) <= 2 else 0
            position = [(note.start, slide)]
            if slide:
                glide = min(span-1, expression_ticks//7)
                if glide > 0:
                    for fraction in (0.33, 0.67, 1.0):
                        position.append((note.start + max(1, round(glide*fraction)),
                                         int(slide*(1-fraction)**2)))
            phrase_end = i+1 == len(ordered) or ordered[i+1].start-note.end > expression_ticks//3
            if span >= expression_ticks and phrase_end:
                for tick in range(note.start+expression_ticks//2, note.end, max(1, expression_ticks//22)):
                    phase = (tick-note.start-expression_ticks//2)/expression_ticks
                    value = vibrato_depth*min(1.0, phase*3)*np.sin(2*np.pi*phase*vibrato_cycles)
                    position.append((tick, int(value)))
            position.append((note.end, 0))
            position = (pitch_curves or {}).get(note.start, bends.get(note.start, position))
            timeline.extend((tick, 1, Message("pitchwheel", channel=channel, pitch=value))
                            for tick, value in position if tick <= limit)
            previous = note
    clock = 0
    for tick, _, msg in sorted(timeline, key=lambda row: row[:2]):
        track.append(msg.copy(time=tick-clock))
        clock = tick
    track.append(MetaMessage("end_of_track", time=limit-clock))
    return track


def response_phrases(melody, harmony, profile, rests):
    """Answer the source melody in its gaps, using the motif contour and current chord."""
    spans = []
    for position, pitch, duration in sorted(melody):
        if spans and position <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], position + duration)
        else:
            spans.append([position, position + duration])
    if not spans:
        return []
    limit = len(harmony) * 8
    gaps = [(0, spans[0][0])] + [(left[1], right[0]) for left, right in zip(spans, spans[1:])]
    gaps.append((spans[-1][1], limit))
    phrases = []
    last_phrase = -24
    for left, right in gaps:
        start = 2 * ((left + int(left > 0) + 1) // 2)
        end = min(limit, right - (1 if right < limit else 0))
        if end - start < 6 or start - last_phrase < 14:
            continue
        history = [n for n in melody if max(0, left-42) <= n[0] < left][-5:]
        if len(history) < 2:
            history = [n for n in melody if n[0] >= right][:5]
        if len(history) < 2:
            continue
        # Preserve the rhythm and interval contour of a source phrase.
        # The phrase can cross a chord change, but its arrival lands on the harmony.
        width = min(end-start, 31)
        history = history[-min(len(history), max(2, width//3)):]
        origin = history[0][0]
        original_width = max(1, history[-1][0] + history[-1][2] - origin)
        scale = min(1.0, (width-1) / original_width)
        offsets = [round((note[0]-origin)*scale) for note in history]
        if len(set(offsets)) != len(offsets):
            continue
        events = []
        last_pos = start + offsets[-1]
        final_chord = harmony[last_pos//8]
        tones = {(final_chord["root"] + v) % 12 for v in final_chord["intervals"]}
        intervals = [note[1]-history[-1][1] for note in history]
        pool = [p for p in range(59, 83) if p % 12 in tones
                and all(55 <= p+interval <= 85 for interval in intervals)]
        if not pool:
            continue
        resolution = min(pool, key=lambda p: (abs(p-np.clip(history[-1][1], 62, 76)), abs(p-69)))
        for i, (offset, interval) in enumerate(zip(offsets, intervals)):
            pos = start + offset
            if pos >= end-1 or pos // 8 in rests:
                break
            phrase_end = start + offsets[i+1] if i+1 < len(offsets) else start + width
            duration = max(1, round(history[i][2]*scale)) if i+1 < len(offsets) else width-offset
            stop = min(end, phrase_end, pos + duration)
            while stop > pos+1 and any(s in rests for s in range(pos//8, (stop-1)//8+1)):
                stop -= 1
            accent = 8 if i in (0, len(offsets)-1) else 0
            velocity = int(np.clip(70 + 14 * profile[pos//8, 0] + accent, 59, 98))
            events.append((pos, stop, resolution + interval, velocity))
        if len(events) >= 2:
            phrases.append(events)
            last_phrase = start
    return phrases


def produce_guitars(path, harmony, style, bars, melody, profile, rests, expression_model=None,
                    *, riff_slots=(), riff_returns=(), vibrato_profile=None, tab_sequence=None,
                    phrase_guitar=None, motif_continuation=None):
    """Write a featured melodic guitar and distinct rhythm/quiet-section parts."""
    midi = MidiFile(path)
    ticks = midi.ticks_per_beat
    limit = bars * 4 * ticks
    index, track = next((i, t) for i, t in enumerate(midi.tracks) if t.name == "rhythm")
    program = 30 if style == "metal" else 29
    hits = defaultdict(list)
    for start, end, pitch, velocity in track_pitch_events(midi, (index, 1, program, "rhythm")):
        hits[start].append(Attack(start, end, pitch, velocity))
    from .riff_melody import riff_hook_phrases

    sections = []
    section_slots = set()
    if phrase_guitar is not None:
        from .phrase_guitar import section_guitars

        sections = section_guitars(phrase_guitar, profile, rests, riff_returns, melody,
                                   [round(4*tick/ticks) for tick in hits])
        for bar, _ in sections:
            section_slots.update(range((bar-1)*2, (bar-1)*2+8))
    hooks = riff_hook_phrases(melody, harmony, riff_returns, continuation=motif_continuation, rests=rests)
    hook_blocks = [(16*(bar-1), max(16*(bar+1), phrase[-1][1])) for bar, _, phrase in hooks]
    phrases = [phrase for phrase in response_phrases(melody, harmony, profile, rests)
               if all(phrase[-1][1] <= left or phrase[0][0] >= right for left, right in hook_blocks)]
    phrases.extend(notes for _, _, notes in hooks)
    if sections:
        # Leave the foreground free of very short decorative fragments while
        # the section accompaniment establishes a longer line.
        phrases = [phrase for phrase in phrases if len({row[2] % 12 for row in phrase}) >= 3
                   and phrase[-1][1]-phrase[0][0] >= 12]
    phrases.sort(key=lambda phrase: phrase[0][0])
    lowered_phrases = []
    for phrase in phrases:
        pitches = [note[2] for note in phrase]
        lower = 12 if max(pitches) >= 72 and min(pitches) >= 55 else 0
        voiced_phrase = []
        for start, end, pitch, velocity in phrase:
            pitch -= lower
            if voiced_phrase:
                previous_start, previous_end, previous_pitch, previous_velocity = voiced_phrase[-1]
                if abs(pitch-previous_pitch) == 12 and start-previous_end <= 1:
                    voiced_phrase[-1] = (previous_start, end, previous_pitch, previous_velocity)
                    continue
                if start-previous_end <= 1 and 0 < abs(pitch-previous_pitch) <= 2:
                    velocity -= 13
            voiced_phrase.append((start, end, pitch, velocity))
        lowered_phrases.append(voiced_phrase)
    phrases = lowered_phrases
    tempo = next((msg.tempo for msg in midi.tracks[0] if msg.type == "set_tempo"), 500000)
    if expression_model is not None:
        from .guitar_expression import apply_expression

        expression = json.loads(expression_model.read_text(encoding="utf-8"))
        phrases = [apply_expression(expression, phrase, tempo / 4_000_000) for phrase in phrases]
    answers = {pos // 8 for group in phrases for start, end, _, _ in group for pos in range(start, end)}
    quiet_cut = float(np.quantile(profile[:, 0], 0.43))
    opened, doubled, muted, muted_right, upper, arpeggio = [], [], [], [], [], []
    starts = sorted(hits)
    for index, start in enumerate(starts):
        notes = hits[start]
        eighth_repeat = index > 0 and start - starts[index-1] <= ticks // 2
        grid = round(4 * start / ticks)
        slot = min(len(harmony)-1, start // (2*ticks))
        chord = harmony[slot]
        if slot in section_slots:
            continue
        # Keep open space when the lead answers or the source deliberately thins out.
        repeating = slot in riff_slots
        quiet = profile[slot, 0] <= quiet_cut and not repeating
        if not repeating and (quiet or slot in answers) and grid % 4:
            continue
        anchor = grid % 8 == 0 or index == len(starts) - 1
        accents = 10 if grid % 4 == 0 else (-5 if grid % 2 else 1)
        is_muted = (style == "metal" and eighth_repeat and not anchor and not quiet
                    and (repeating or slot not in answers))
        velocity = int(np.clip(np.mean([n.velocity for n in notes])+accents, 44, 122))
        root = 38 + (chord["root"] - 38) % 12 if style == "metal" else 40 + (chord["root"] - 40) % 12
        available = {n.pitch % 12 for n in notes}
        if quiet:
            tones = list(dict.fromkeys(chord["intervals"]))
            pitch = 55 + (chord["root"] - 55) % 12 + tones[(grid//4) % len(tones)]
            arpeggio.append(Attack(start, min(limit, start+ticks*5//6), pitch, velocity-12))
            continue
        low = [root]
        if not is_muted and (root + 7) % 12 in available:
            low.append(root+7)
        elif not is_muted and (root + 6) % 12 in available:
            low.append(root+6)
        if style == "rock":
            low.extend(root + interval for interval in (3, 4)
                       if (root + interval) % 12 in available)
        stop = max(n.end for n in notes)
        if is_muted:
            stop = min(stop, start + max(2, ticks * 11 // 100))
        pick = muted if is_muted else opened
        second = muted_right if is_muted else doubled
        delay = max(1, ticks * (8 + index % 5) // 1000)
        for string, pitch in enumerate(sorted(set(low))):
            attack = start + string * max(1, ticks // 95)
            pick.append(Attack(attack, stop, pitch, velocity-string*6))
            if index + 1 == len(starts) or start + delay < starts[index+1]:
                second.append(Attack(attack + delay, min(limit, stop + delay), pitch,
                                     max(35, velocity - 7 + index % 5 - string*4)))
        # Keep thirds, sevenths and altered tones above the distorted low guitar.
        upper_tones = (available - {pitch % 12 for pitch in low}) if style != "metal" or anchor else set()
        for pitch_class in sorted(upper_tones):
            pitch = 60 + pitch_class
            upper.append(Attack(start, max(n.end for n in notes), pitch,
                                max(40, velocity - (16 if is_muted else 9))))
    for _, line in sections:
        for grid, stop_grid, voiced in line:
            slot = grid//8
            chord = harmony[slot]
            bass = 38 + (chord["root"]-38) % 12
            has_fifth = 7 in chord["intervals"]
            notes = (bass, bass+7, bass+12) if voiced and has_fifth else (bass, bass+12) if voiced else (bass,)
            for later in range(slot+1, min(len(harmony), (stop_grid+7)//8)):
                if harmony[later]["root"] != chord["root"] or harmony[later]["intervals"] != chord["intervals"]:
                    stop_grid = later*8
                    break
            start, stop = grid*ticks//4, min(limit, stop_grid*ticks//4)
            velocity = int(78 + 9*(grid % 4 == 0) + 11*profile[slot, 0])
            for string, pitch in enumerate(notes):
                # Each string meets the pick at a slightly different instant.
                left = start + string*max(1, ticks//115)
                right = start + (len(notes)-1-string)*max(1, ticks//100) + max(1, ticks//120)
                if voiced:
                    opened.append(Attack(left, stop, pitch, velocity-string*4))
                    doubled.append(Attack(right, stop, pitch, velocity-5-string*3))
                else:
                    gated = min(stop, start+max(2, ticks//5))
                    muted.append(Attack(left, gated, pitch, velocity-9))
                    muted_right.append(Attack(right, gated, pitch, velocity-12))
    midi.tracks = [track for track in midi.tracks if track.name != "rhythm"]
    lanes = (("guitar_open_L", 1, program, 32, opened), ("guitar_open_R", 4, program, 96, doubled),
             ("guitar_muted_L", 5, 28, 30, muted), ("guitar_muted_R", 6, 28, 98, muted_right),
             ("harmony_upper", 7, 27, 64, upper), ("guitar_arpeggio", 8, 27, 53, arpeggio))
    for name, channel, instrument, pan, notes in lanes:
        if notes:
            midi.tracks.append(performance_track(name, channel, instrument, pan, notes, limit))
    fingerings = []
    featured = []
    if tab_sequence is not None:
        from .tab_sequence import annotate_sequence

    for group in phrases:
        fingers = annotate_sequence(tab_sequence, group) if tab_sequence is not None else []
        if fingers:
            fingerings.append({"start_beat": group[0][0]/4,
                               "strings": [item[0] for item in fingers],
                               "frets": [item[1] for item in fingers]})
        for i, (start, end, pitch, velocity) in enumerate(group):
            string = fingers[i][0] if fingers else None
            featured.append(Attack(start*ticks//4, end*ticks//4, pitch, velocity, string))
    _, continuous_moves = connected_attacks(featured, ticks)
    if featured:
        params = {}
        if vibrato_profile is not None:
            vibrato = json.loads(vibrato_profile.read_text(encoding="utf-8"))
            rate_enabled, depth_enabled = vibrato["enabled"]
            if rate_enabled:
                params["vibrato_cycles"] = vibrato["rate_hz"] * tempo / 1_000_000
            if depth_enabled:
                params["vibrato_depth"] = vibrato["depth_cents"] * 8192 / 200
        midi.tracks.append(performance_track("guitar_feature", 10, program, 69, featured, limit,
                                             expression_ticks=ticks, **params))
    midi.save(path)
    return {
        **{name: len(notes) for name, _ch, _program, _pan, notes in lanes},
        "guitar_feature": len(featured),
        "melodic_hooks": [{"bar": bar, "instrumental": instrumental, "pitches": [n[2] for n in notes]}
                          for bar, instrumental, notes in hooks],
        "learned_motif_bars": [bar for bar, instrumental, notes in hooks
                               if instrumental and notes[-1][0] >= 16*(bar+1)],
        "rendered_feature_pitches": [{"start_beat": phrase[0][0]/4, "pitches": [n[2] for n in phrase]}
                                     for phrase in phrases],
        "expression_model": expression_model.name if expression_model is not None else None,
        "vibrato_profile": vibrato_profile.name if vibrato_profile is not None else None,
        "lead_fingerings": fingerings,
        "continuous_same_string_moves": len(continuous_moves),
        "four_bar_guitar_sections": [{"bar": bar, "end_bar": bar+3, "attacks": len(line),
                                      "ringing_chords": sum(bool(item[2]) for item in line)}
                                     for bar, line in sections],
        "feature_phrases": [{"start_beat": group[0][0]/4, "notes": len(group)} for group in phrases],
    }


def soundfont_preset(path, percussion=False):
    """Read the small preset table without loading the SoundFont's sample data."""
    with path.open("rb") as stream:
        if stream.read(4) != b"RIFF":
            raise ValueError(f"{path.name} is not a SoundFont")
        stream.read(4)
        if stream.read(4) != b"sfbk":
            raise ValueError(f"{path.name} is not a SoundFont")
        while header := stream.read(8):
            key, size = unpack("<4sI", header)
            end = stream.tell() + size
            if key == b"LIST" and stream.read(4) == b"pdta":
                while stream.tell() + 8 <= end:
                    sub, length = unpack("<4sI", stream.read(8))
                    if sub == b"phdr":
                        raw = stream.read(length)
                        presets = [unpack("<HH", raw[i+20:i+24]) for i in range(0, len(raw)-38, 38)]
                        if not presets:
                            break
                        matching = [(program, bank) for program, bank in presets if (bank == 128) == percussion]
                        return (matching or presets)[0]
                    stream.seek(length + length % 2, 1)
            stream.seek(end + size % 2)
    raise ValueError(f"No instrument presets in {path.name}")


MULDJORD_DRUM_NOTES = {35: 49,36: 48,37: 65,38: 50,39: 65,40: 51,41: 64,42: 52,
                      43: 64,44: 52,45: 63,46: 53,47: 62,48: 61,49: 58,50: 61,
                      51: 54,52: 60,53: 55,55: 59,56: 60,57: 59,59: 56}


def retarget_track(track, program, bank, *, percussion=False, drum_notes=None):
    source_channel = next(msg.channel for msg in track if hasattr(msg, "channel"))
    channel = 9 if percussion and bank == 128 else (0 if source_channel == 9 else source_channel)
    output = MidiTrack()
    output.name = track.name
    output.append(Message("control_change", channel=channel, control=0, value=0 if bank == 128 else bank//128))
    output.append(Message("control_change", channel=channel, control=32, value=0 if bank == 128 else bank % 128))
    output.append(Message("program_change", channel=channel, program=program))
    pending = 0
    for msg in track:
        pending += msg.time
        if msg.type in {"track_name", "program_change"}:
            continue
        if hasattr(msg, "channel"):
            msg = msg.copy(channel=channel)
        if drum_notes and msg.type in {"note_on","note_off"}:
            msg = msg.copy(note=drum_notes.get(msg.note,msg.note))
        output.append(msg.copy(time=pending))
        pending = 0
    return output


def vocal_backing_balance(mixes, rate):
    """Ride the backing bus against the vocal, with a ceiling for vocal gaps."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    voice = mixes["lead"]
    backing = sum(stem for name, stem in mixes.items() if name != "lead")
    hop = max(1, rate // 50)

    def rms(audio):
        power = np.mean(np.square(audio, dtype=np.float32), axis=1)
        starts = np.arange(0, len(audio), hop)
        lengths = np.minimum(hop, len(audio) - starts)
        means = np.add.reduceat(power, starts) / lengths
        averaged = uniform_filter1d(means.astype(np.float64), size=7, mode="nearest")
        return np.sqrt(np.maximum(averaged, 0))

    vocal_rms = rms(voice)
    reference = float(np.quantile(vocal_rms, 0.78))
    if reference < 0.008:
        # For tracks with sparse vocals, compute the reference on audible phrases.
        audible = vocal_rms[vocal_rms >= 0.008]
        if not len(audible):
            return {}
        reference = float(np.quantile(audible, 0.64))
    backing_rms = rms(backing)
    # Follow vocal phrases with headroom, while keeping breaks below a typical vocal phrase.
    voice_presence = np.clip((vocal_rms/reference - 0.22) / 0.40, 0, 1)
    maximum = ((1-voice_presence) * 0.43 * reference
               + voice_presence * 0.48 * np.maximum(vocal_rms, 0.38 * reference))
    desired = np.minimum(1, maximum / np.maximum(backing_rms, 1e-7))
    # Look ahead for attacks and let the backing recover across the phrase boundary.
    attacked = minimum_filter1d(desired, size=5, mode="nearest")
    gain = attacked.copy()
    release = np.exp(-(hop / rate) / 0.40)
    for i in range(1, len(gain)):
        gain[i] = min(gain[i], release * gain[i-1] + (1-release) * gain[i])
    x = np.arange(len(gain))*hop + hop/2
    envelope = np.interp(np.arange(len(voice)), x, gain).astype(np.float32)[:, None]
    for name, stem in mixes.items():
        if name != "lead":
            stem *= envelope
    voiced = vocal_rms >= 0.52 * reference
    if not voiced.any():
        return {}
    ratio = lambda samples: 20 * np.log10(np.maximum(samples[voiced], 1e-7) / vocal_rms[voiced])
    return {
        "voiced_frames": int(voiced.sum()),
        "backing_vs_vocal_p90_db_before": round(float(np.quantile(ratio(backing_rms), 0.9)), 2),
        "backing_vs_vocal_p90_db_after": round(float(np.quantile(ratio(rms(backing * envelope)), 0.9)), 2),
    }


def midi_tick_seconds(midi):
    boundaries, tempos = [0], [500000]
    end = 0
    for msg in midi.merged_track:
        end += msg.time
        if msg.type == "set_tempo":
            if boundaries[-1] == end:
                tempos[-1] = msg.tempo
            else:
                boundaries.append(end)
                tempos.append(msg.tempo)
    seconds = np.empty(end+1)
    elapsed = 0.0
    for left, right, tempo in zip(boundaries, boundaries[1:]+[end+1], tempos):
        seconds[left:right] = elapsed + tick2second(np.arange(right-left), midi.ticks_per_beat, tempo)
        elapsed += tick2second(right-left, midi.ticks_per_beat, tempo)
    return seconds


def _split_rhythm_for_render(midi, profile):
    """Create a render-only copy of `midi` splitting a single `rhythm` track into stereo/muted lanes.

    Does NOT alter the saved cover.mid or touch lead, bass, drums, or guitar_feature tracks.
    - "standard": returns `midi` untouched.
    - "stereo_double": splits `rhythm` into panned `guitar_open_L` (pan 36) and `guitar_open_R` (pan 92)
      with deterministic micro-timing (~14-18 ms), velocity layering, and subtle +-4 cent detune
      to avoid mono comb-filter cancellation.
    - "stereo_palm_mute": additionally routes short damped rhythm hits (duration <= 0.36 beats)
      to `guitar_muted_L` / `guitar_muted_R` so `render_mix(..., mute_bank=palm_mutes.npz)` renders
      them with alternating recorded palm-mute takes.
    """
    if profile == "standard" or not any(t.name == "rhythm" for t in midi.tracks[1:]):
        return midi
    if profile not in ("stereo_double", "stereo_palm_mute"):
        raise ValueError(f"Unsupported guitar_render_profile: {profile}")

    tpb = midi.ticks_per_beat
    out = MidiFile(ticks_per_beat=tpb)
    out.tracks.append(midi.tracks[0])
    total_ticks = max(sum(m.time for m in tr) for tr in midi.tracks)

    rhythm_idx = None
    rhythm_track = None
    for idx, tr in enumerate(midi.tracks[1:], 1):
        if tr.name == "rhythm":
            rhythm_idx, rhythm_track = idx, tr
        else:
            out.tracks.append(tr)
    if rhythm_track is None:
        return midi

    program = next((m.program for m in rhythm_track if m.type == "program_change"), 30)
    channel = next((m.channel for m in rhythm_track if hasattr(m, "channel")), 1)
    raw_notes = sorted(track_pitch_events(midi, (rhythm_idx, channel, program, rhythm_track.name)))
    if not raw_notes:
        out.tracks.append(rhythm_track)
        return out

    # Cluster simultaneous / strummed chord strikes (within tpb // 24 ticks ~ 20 ticks at 480 tpb)
    strum_tol = max(1, tpb // 24)
    clusters = []
    for ev in raw_notes:
        if clusters and ev[0] - clusters[-1][0][0] <= strum_tol:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])

    sec_by_tick = midi_tick_seconds(midi)
    max_t_idx = len(sec_by_tick) - 1
    # Estimate local seconds-per-beat around each strike for tempo-independent Haas micro-delay (ms)
    def _ms_to_ticks(start_tick: int, target_ms: float) -> int:
        s0 = float(sec_by_tick[min(start_tick, max_t_idx)])
        target_s = s0 + target_ms / 1000.0
        t1 = int(np.searchsorted(sec_by_tick, target_s, side="left"))
        return max(1, t1 - start_tick)

    # Pre-compute cluster start times and right-lane start times so right-lane tails NEVER overrun next attacks
    cluster_is_mute = []
    cluster_delay_ticks = []
    for c_idx, cluster in enumerate(clusters):
        med_dur_beats = float(np.median([(e - s) for s, e, _, _ in cluster])) / tpb
        is_mute = (profile == "stereo_palm_mute") and (med_dur_beats <= 0.36)
        # Tempo-independent Haas delay: 6.5-8.0 ms on tight palm mutes, 10.5-12.5 ms on open chords
        target_ms = (6.5 + 0.75 * (c_idx % 3)) if is_mute else (10.5 + 1.0 * (c_idx % 3))
        cluster_is_mute.append(is_mute)
        cluster_delay_ticks.append(_ms_to_ticks(cluster[0][0], target_ms))

    open_l, open_r, muted_l, muted_r = [], [], [], []
    choke_gap = max(2, tpb // 64)
    for c_idx, cluster in enumerate(clusters):
        is_mute = cluster_is_mute[c_idx]
        delay = cluster_delay_ticks[c_idx]
        next_start = clusters[c_idx + 1][0][0] if c_idx + 1 < len(clusters) else total_ticks
        next_is_mute = cluster_is_mute[c_idx + 1] if c_idx + 1 < len(clusters) else False
        next_start_r = (
            min(next_start + cluster_delay_ticks[c_idx + 1], total_ticks)
            if c_idx + 1 < len(clusters)
            else total_ticks
        )
        # If an open chord leads into a tight palm-mute strike, stop the open chord cleanly just before the mute
        open_to_mute_gap = max(choke_gap, tpb // 32) if (not is_mute and next_is_mute) else choke_gap
        max_end_l = max(cluster[0][0] + 1, min(total_ticks, next_start - open_to_mute_gap))
        for s, e, pitch, vel in cluster:
            end_l = min(e, max_end_l, total_ticks)
            if end_l <= s:
                continue
            s_r = min(s + delay, max(s + 1, next_start - 1), total_ticks - 1)
            max_end_r = max(s_r + 1, min(total_ticks, next_start - choke_gap, next_start_r - open_to_mute_gap))
            end_r = min(e + delay, max_end_r, total_ticks)
            if end_r <= s_r:
                end_r = min(total_ticks, s_r + max(1, min(end_l - s, max_end_r - s_r)))
            if is_mute:
                muted_l.append(Attack(s, end_l, pitch, vel))
                muted_r.append(Attack(s_r, end_r, pitch, max(38, vel - 5)))
            else:
                open_l.append(Attack(s, end_l, pitch, vel))
                open_r.append(Attack(s_r, end_r, pitch, max(38, vel - 8)))

    def make_lane(name, ch, prog, pan, attacks, detune=0):
        tr = performance_track(name, ch, prog, pan, attacks, total_ticks)
        if detune != 0:
            # Insert subtle constant detune after pan CC and reset to 0 before end_of_track
            tr.insert(2, Message("pitchwheel", channel=ch, pitch=detune, time=0))
            tr.insert(len(tr) - 1, Message("pitchwheel", channel=ch, pitch=0, time=0))
        return tr

    if open_l:
        out.tracks.append(make_lane("guitar_open_L", 1, program, 36, open_l, detune=-140))
    if open_r:
        out.tracks.append(make_lane("guitar_open_R", 4, program, 92, open_r, detune=180))
    if muted_l:
        out.tracks.append(make_lane("guitar_muted_L", 5, 28, 32, muted_l, detune=0))
    if muted_r:
        out.tracks.append(make_lane("guitar_muted_R", 6, 28, 96, muted_r, detune=0))
    return out


def _apply_open_to_mute_choke(open_audio, midi, rate, seconds_by_tick):
    """Smoothly choke FluidSynth's open-guitar release tail right when recorded palm-mute hits begin.

    Prevents distorted open-chord sustain tails from smearing across subsequent tight palm-mute chugs,
    releasing smoothly right before the next open chord attack.
    """
    max_idx = len(seconds_by_tick) - 1

    def _onsets(prefixes):
        pts = []
        for tr in midi.tracks[1:]:
            if any(tr.name.startswith(p) for p in prefixes):
                tk = 0
                for msg in tr:
                    tk += msg.time
                    if msg.type == "note_on" and msg.velocity:
                        pts.append(float(seconds_by_tick[min(tk, max_idx)]))
        return sorted(pts)

    mute_onsets = _onsets(("guitar_muted",))
    open_onsets = _onsets(("guitar_open",))
    if not mute_onsets or not open_onsets:
        return open_audio

    n = len(open_audio)
    env = np.ones(n, dtype=np.float32)
    fade = max(8, round(0.014 * rate))  # 14 ms smooth raised-cosine choke
    open_arr = np.asarray(open_onsets, dtype=np.float64)

    # Group contiguous mute strikes that happen before the next open attack into one mute window
    i = 0
    while i < len(mute_onsets):
        m_start = mute_onsets[i]
        idx_open = int(np.searchsorted(open_arr, m_start + 0.008, side="left"))
        next_open = float(open_arr[idx_open]) if idx_open < len(open_arr) else (n / rate)
        # Advance past all mutes inside this same open-to-open mute window
        while i < len(mute_onsets) and mute_onsets[i] < next_open - 0.004:
            i += 1
        s0 = max(0, min(n, round((m_start - 0.004) * rate)))
        s1 = max(s0, min(n, round((next_open - 0.006) * rate)))
        if s1 <= s0 + 4:
            continue
        f_in = min(fade, s1 - s0)
        if f_in > 1:
            t = np.linspace(0.0, np.pi, f_in, dtype=np.float32)
            env[s0 : s0 + f_in] = np.minimum(env[s0 : s0 + f_in], 0.04 + 0.96 * 0.5 * (1.0 + np.cos(t)))
        if s0 + f_in < s1:
            env[s0 + f_in : s1] = np.minimum(env[s0 + f_in : s1], 0.04)
        f_out = min(fade, n - s1)
        if f_out > 1:
            t = np.linspace(0.0, np.pi, f_out, dtype=np.float32)
            ramp_up = 0.04 + 0.96 * 0.5 * (1.0 - np.cos(t))
            env[s1 : s1 + f_out] = np.minimum(env[s1 : s1 + f_out], ramp_up)
    return open_audio * env[:, None]


def _vocal_focus_guitar_carve(mixes, rate, *, real_vocal: bool):
    """Apply guitar-only dynamic vocal-presence EQ carve (1.3-3.6 kHz) and measured level ride.

    Preserves drums and bass impact on chorus entries and solo returns while opening clear space
    for active vocals/lead and letting guitars bloom back in vocal gaps.
    """
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import butter, sosfilt

    lead = mixes["lead"]
    guitars = mixes["guitars"]
    hop = rate // 40  # 25 ms analysis hop
    n_frames = len(lead) // hop
    if n_frames < 4:
        return {}

    def _frms(arr):
        t = arr[: n_frames * hop].reshape(n_frames, hop, 2)
        return np.sqrt(np.mean(t ** 2, axis=(1, 2)))

    l_rms = _frms(lead)
    active = l_rms[l_rms > 0.0015]
    if not len(active):
        return {}
    ref = max(0.012, float(np.quantile(active, 0.72)))
    raw_pres = np.clip((l_rms - 0.16 * ref) / (0.68 * ref), 0.0, 1.0)
    # 50 ms lookahead for vocal attacks + smooth 220 ms phrase release so guitars swell back cleanly in gaps
    env_f = maximum_filter1d(raw_pres, size=3, mode="nearest").astype(np.float32)
    rel = float(np.exp(-(hop / rate) / 0.22))
    att = float(np.exp(-(hop / rate) / 0.025))
    smooth = env_f.copy()
    for i in range(1, len(smooth)):
        if env_f[i] >= smooth[i - 1]:
            smooth[i] = att * smooth[i - 1] + (1.0 - att) * env_f[i]
        else:
            smooth[i] = rel * smooth[i - 1] + (1.0 - rel) * env_f[i]
    x = np.arange(len(smooth)) * hop + hop / 2.0
    v_env = np.interp(np.arange(len(lead)), x, smooth).astype(np.float32)[:, None]

    # 1. Dynamic mid-presence band carve (1.3-3.6 kHz) ONLY on rhythm guitars while vocal/lead is active
    pres_sos = butter(2, [1300, 3600], "bandpass", fs=rate, output="sos")
    g_pres = sosfilt(pres_sos, guitars, axis=0).astype(np.float32)
    # Subtract up to 42% (~-4.7 dB in presence band) when v_env == 1.0, 0 dB in vocal gaps!
    carve_depth = 0.42 if real_vocal else 0.44
    guitars_carved = guitars - (carve_depth * v_env) * g_pres

    # 2. Measured guitar-only broadband level ride (-2.8 dB real vocal / -2.5 dB MIDI lead at full v_env)
    duck_lin = 0.28 if real_vocal else 0.25
    guitars_out = guitars_carved * (1.0 - duck_lin * v_env)
    mixes["guitars"] = guitars_out.astype(np.float32)

    # 3. Gentle vocal clarity polish (85 Hz HPF + subtle +1.5 dB presence air on real vocal stem only)
    if real_vocal:
        v_clean = sosfilt(butter(2, 85, "highpass", fs=rate, output="sos"), lead, axis=0).astype(np.float32)
        v_air = sosfilt(butter(2, [2200, 4800], "bandpass", fs=rate, output="sos"), v_clean, axis=0).astype(np.float32)
        mixes["lead"] = (v_clean + 0.16 * v_air).astype(np.float32)

    voiced = l_rms >= 0.35 * ref
    if not voiced.any():
        return {}
    g_before_p = _frms(sosfilt(pres_sos, guitars, axis=0))
    g_after_p = _frms(sosfilt(pres_sos, mixes["guitars"], axis=0))
    return {
        "mode": "vocal_focus_v1",
        "voiced_frames_25ms": int(voiced.sum()),
        "guitar_presence_cut_db_median": round(float(np.median(20 * np.log10(np.maximum(g_after_p[voiced], 1e-7) / np.maximum(g_before_p[voiced], 1e-7)))), 2),
        "drums_ducked_by_vocal": False,
        "bass_ducked_by_vocal": False,
    }


def render_mix(midi_path, out_dir, synth, font, *, lead_audio=None, style="metal", banks=None, mute_bank=None,
               lead_bank=None, guitar_render_profile="standard", mix_profile="standard"):
    """Render synchronized stems and a vocal-aware stereo mix."""
    from scipy.signal import butter, sosfilt
    import soundfile as sf

    if mix_profile not in ("standard", "vocal_focus_v1"):
        raise ValueError(f"Unsupported mix_profile: {mix_profile}")
    midi = _split_rhythm_for_render(MidiFile(midi_path), guitar_render_profile)
    groups = {"drums": ["drums"], "bass": ["bass"], "lead": ["lead"],
              "guitars": [t.name for t in midi.tracks if t.name.startswith(("guitar_", "harmony_", "rhythm"))
                          and t.name != "guitar_feature"]}
    if any(t.name == "guitar_feature" for t in midi.tracks):
        groups["lead_guitar"] = ["guitar_feature"]
    rate = 44100
    stems = {}
    banks = banks or {}
    with TemporaryDirectory(dir=out_dir) as temporary:
        temp = Path(temporary)
        def render_group(names, bank, label, custom=False, percussion=False):
            tracks = [t for t in midi.tracks[1:] if t.name in names]
            if custom and tracks:
                program, bank_number = soundfont_preset(bank, percussion)
                drum_notes = MULDJORD_DRUM_NOTES if percussion and bank.name.casefold().startswith("muldjordkit") else None
                tracks = [retarget_track(t, program, bank_number, percussion=percussion,drum_notes=drum_notes)
                          for t in tracks]
            source = MidiFile(ticks_per_beat=midi.ticks_per_beat)
            source.tracks = [midi.tracks[0], *tracks]
            path, wav = temp/f"{label}.mid", temp/f"{label}.wav"
            source.save(path)
            command = [str(synth), "-ni", "-F", str(wav), "-T", "wav", "-r", str(rate),
                       "-o", "synth.midi-bank-select=mma", "-g", "0.55", str(bank), str(path)]
            finished = subprocess.run(command, capture_output=True, text=True)
            if finished.returncode:
                raise RuntimeError(f"FluidSynth could not render {label}: {finished.stderr.strip()}")
            return sf.read(wav, dtype="float32", always_2d=True)[0]

        for group, names in groups.items():
            if group == "lead" and lead_audio is not None:
                stems[group] = lead_audio
                continue
            if group == "lead_guitar":
                if lead_bank is not None:
                    from .lead_guitar import render_recorded_lead

                    stems[group] = render_recorded_lead(midi, lead_bank, rate, midi_tick_seconds(midi))
                else:
                    feature_bank = banks.get("guitar", font)
                    stems[group] = render_group(names, feature_bank, group, "guitar" in banks)
                continue
            if group != "guitars":
                stems[group] = render_group(names, banks.get(group, font), group,
                                            group in banks, group == "drums")
                continue
            voiced, taken = [], set()
            mute_names = [name for name in names if name.startswith("guitar_muted")]
            if mute_bank is not None and mute_names:
                from .guitar_samples import render_muted

                muted_audio = render_muted(midi, mute_names, mute_bank, rate, midi_tick_seconds(midi))
                voiced.append(("muted", muted_audio))
                taken.update(mute_names)
            for label, prefixes in (("guitar", ("guitar_open", "guitar_muted", "rhythm")),
                                    ("clean", ("harmony_", "guitar_arpeggio"))):
                selection = [name for name in names if name not in taken and name.startswith(prefixes)]
                if label in banks and selection:
                    voiced.append((label, render_group(selection, banks[label], label, True)))
                    taken.update(selection)
            if set(names) - taken or not voiced:
                voiced.append(("fallback", render_group(set(names) - taken, font, "guitars_fallback")))
            # Choke FluidSynth's open-guitar release tail cleanly at palm-mute attacks, then match active RMS
            # (-2.2 dB underneath open hits) so muted chugs and open chords transition seamlessly without bleed.
            if guitar_render_profile == "stereo_palm_mute" and len(voiced) >= 2:
                sec_map = midi_tick_seconds(midi)
                voiced = [
                    (lbl, _apply_open_to_mute_choke(arr, midi, rate, sec_map) if lbl == "guitar" else arr)
                    for lbl, arr in voiced
                ]
                open_layers = [arr for lbl, arr in voiced if lbl != "muted"]
                muted_idx = next((i for i, (lbl, _) in enumerate(voiced) if lbl == "muted"), None)
                if open_layers and muted_idx is not None:
                    def _active_rms(arr):
                        hop = rate // 20
                        trim = arr[:len(arr) // hop * hop]
                        if not len(trim):
                            return 0.0
                        r = np.sqrt(np.mean(trim.reshape(-1, hop, 2) ** 2, axis=(1, 2)))
                        act = r[r > max(0.001, 0.15 * float(r.max(initial=0)))]
                        return float(np.quantile(act, 0.65)) if len(act) else 0.0
                    open_r = _active_rms(open_layers[0])
                    mute_r = _active_rms(voiced[muted_idx][1])
                    if open_r > 0.002 and mute_r > 0.002:
                        # Target palm-mutes ~2.2 dB below open power chords (0.78x) for realistic guitar punch
                        scale = float(np.clip((0.78 * open_r) / mute_r, 0.15, 2.5))
                        voiced[muted_idx] = ("muted", voiced[muted_idx][1] * scale)
            layers = [arr for _, arr in voiced]
            width = max(map(len, layers))
            stems[group] = sum(np.pad(layer, ((0, width-len(layer)), (0, 0))) for layer in layers)
    size = max(map(len, stems.values()))
    mixes = {}
    balance = {}
    if mix_profile == "vocal_focus_v1":
        targets = {
            "drums": 0.062 if lead_audio is not None else 0.056,
            "bass": 0.048,
            "lead": 0.098 if lead_audio is not None else 0.076,
            "guitars": 0.052,
            "lead_guitar": 0.048,
        }
    else:
        targets = {
            "drums": 0.045,
            "bass": 0.042,
            "lead": 0.104 if lead_audio is not None else 0.067,
            "guitars": 0.049,
            "lead_guitar": 0.041,
        }
    for key, values in stems.items():
        if key in ("guitars", "lead_guitar", "bass"):
            cutoff = 105 if key != "bass" else 38
            values = sosfilt(butter(2, cutoff, "highpass", fs=rate, output="sos"), values, axis=0)
        if key == "guitars":
            # The distorted guitar font already contains amp coloration.
            values = sosfilt(butter(2, 4900, "lowpass", fs=rate, output="sos"), values, axis=0)
        if key == "lead_guitar":
            values = sosfilt(butter(2, 3800, "lowpass", fs=rate, output="sos"), values, axis=0)
        # Balance stems using active 50 ms frames. A silent intro should not turn
        # up the whole drum kit and an encoded vocal has an unrelated input gain.
        frame = rate // 20
        complete = values[:len(values)//frame*frame]
        rms = np.sqrt(np.mean(complete.reshape(-1, frame, 2)**2, axis=(1, 2)))
        active = rms[rms > max(0.001, 0.12 * float(rms.max(initial=0)))]
        target = targets[key]
        gain = float(np.clip(target / max(0.003, np.quantile(active, 0.65)), 0.32, 5.0)) if len(active) else 1.0
        balance[key] = gain
        stem = np.pad(values * gain, ((0, size-len(values)), (0, 0)))
        mixes[key] = stem
    if "lead_guitar" in mixes:
        def envelope(stem):
            curve = sosfilt(butter(2, 11, "lowpass", fs=rate, output="sos"),
                            np.mean(stem**2, axis=1))
            return np.sqrt(np.maximum(0, curve))[:, None]

        presence = np.clip(envelope(mixes["lead_guitar"]) / 0.068, 0, 1)
        mixes["guitars"] *= 1 - (0.28 if mix_profile == "vocal_focus_v1" else 0.24) * presence
        if lead_audio is not None:
            vocal_presence = np.clip((envelope(mixes["lead"]) - 0.026) / 0.095, 0, 1)
            mixes["lead_guitar"] *= 1 - 0.5 * vocal_presence
    if mix_profile == "vocal_focus_v1":
        bus_balance = _vocal_focus_guitar_carve(mixes, rate, real_vocal=(lead_audio is not None))
    else:
        bus_balance = vocal_backing_balance(mixes, rate) if lead_audio is not None else {}
    mix = np.sum(list(mixes.values()), axis=0)
    if not np.isfinite(mix).all():
        raise ValueError("The mix contains non-finite samples")
    peak = max(float(np.abs(mix).max()), *(float(np.abs(stem).max()) for stem in mixes.values()))
    if mix_profile == "vocal_focus_v1":
        # Preserve consistent perceived loudness while soft-limiting isolated drum transients cleanly (0 clipping)
        shared = min(1.5, 0.94 / max(1e-6, peak))
        mix_scaled = mix * shared
        # Gentle soft-knee safety limiter only above 0.88 linear (-1.1 dBFS)
        knee = 0.88
        mag = np.abs(mix_scaled)
        over = mag > knee
        if np.any(over):
            sign = np.sign(mix_scaled[over])
            mix_scaled = mix_scaled.copy()
            mix_scaled[over] = sign * (knee + 0.07 * np.tanh((mag[over] - knee) / 0.07))
        for name, stem in mixes.items():
            sf.write(out_dir/f"{name}.wav", np.clip(stem * shared, -1, 1), rate, subtype="PCM_24")
        sf.write(out_dir/"cover.wav", np.clip(mix_scaled, -0.96, 0.96), rate, subtype="PCM_24")
        final_peak = float(np.abs(np.clip(mix_scaled, -0.96, 0.96)).max())
    else:
        shared = min(1.5, 0.96 / max(1e-6, peak))
        for name, stem in mixes.items():
            sf.write(out_dir/f"{name}.wav", np.clip(stem * shared, -1, 1), rate, subtype="PCM_24")
        sf.write(out_dir/"cover.wav", mix * shared, rate, subtype="PCM_24")
        final_peak = float(np.abs(mix * shared).max())
    return {"sample_rate": rate, "seconds": size / rate, "peak": final_peak,
            "guitar_render_profile": guitar_render_profile, "mix_profile": mix_profile,
            "soundfonts": {"general": font.name, **{key: path.name for key, path in banks.items()}},
            "recorded_palm_mutes": mute_bank.name if mute_bank is not None else None,
            "stem_gain": balance, "vocal_backing_balance": bus_balance,
            "master_gain": shared, "stems": list(stems)}
