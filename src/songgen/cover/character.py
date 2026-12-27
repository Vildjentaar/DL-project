"""Source harmony and phrase activity for a melody-preserving arrangement."""

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
import re

from mido import Message, MidiFile, MidiTrack, MetaMessage, bpm2tempo
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..data.drums import gm_to_class
from .band_plan import DRUM_ROLES, STEPS
from .pilot_data import choose_roles
from .prototype import CHANNELS, TICKS_PER_BEAT


ROOTS = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
CHORD_MARKER = re.compile(r"([A-G][#b]*)(?::([^/]*))?(?:/([A-G][#b]*))?")
VOICINGS = {
    "M": (0, 4, 7), "maj": (0, 4, 7), "": (0, 4, 7),
    "m": (0, 3, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "D7": (0, 4, 7, 10),
    "M7": (0, 4, 7, 11), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
    "min7": (0, 3, 7, 10), "sus2": (0, 2, 7), "sus4": (0, 5, 7),
    "dim": (0, 3, 6), "o": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7),
    "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
}
TEMPLATES = tuple(dict.fromkeys(VOICINGS.values()))
PROFILE_CHANNELS = 3


@dataclass(frozen=True)
class SourceChord:
    root: int
    tones: tuple[int, ...]
    bass: int
    origin: str = field(compare=False)

    @property
    def planner_id(self):
        quality = 1 if 3 in self.tones else 0 if 4 in self.tones else 2
        return self.root * 3 + quality


def pitch_class(name):
    return (ROOTS[name[0]] + name.count("#") - name.count("b")) % 12


def parse_chord(text):
    match = CHORD_MARKER.fullmatch(text.strip())
    if not match:
        return None
    root, symbol, inversion = match.groups()
    tones = VOICINGS.get(symbol or "")
    if tones is None:
        return None
    root = pitch_class(root)
    return SourceChord(root, tones, pitch_class(inversion) if inversion else root, "marker")


def track_pitch_events(source, key):
    index, channel, target_program, _ = key
    program = tick = 0
    pending = defaultdict(deque)
    for msg in source.tracks[index]:
        tick += msg.time
        if getattr(msg, "channel", None) != channel:
            continue
        if msg.type == "program_change":
            program = msg.program
        elif msg.type == "note_on" and msg.velocity:
            pending[msg.note].append((tick, msg.velocity, program))
        elif msg.type in ("note_on", "note_off") and pending.get(msg.note):
            start, velocity, played_program = pending[msg.note].popleft()
            if played_program == target_program and tick > start:
                yield start, tick, msg.note, velocity


def activity_profile(level):
    """Encode absolute activity, song-relative activity, and rises over two bars."""
    level = np.asarray(level, dtype=np.float32)
    pooled = np.repeat([level[i:i+2].mean() for i in range(0, len(level), 2)], 2)[:len(level)]
    lo, hi = np.quantile(pooled, (0.15, 0.85))
    relative = np.clip((pooled - (lo + hi) / 2) / max(0.12, hi - lo), -0.75, 0.75)
    padded = np.pad(pooled, (4, 0), mode="edge")
    rise = np.clip((pooled - padded[:-4]) * 2, -1, 1)
    return np.stack((pooled, relative, rise), axis=-1).astype(np.float32)


def source_profile(parts, lead, slots, source=None, lead_key=None):
    paired = choose_roles(parts, require_drums=False)
    channels = np.zeros((slots, 5, STEPS), dtype=np.float32)
    role_notes = [paired["bass"], paired["rhythm"]] if paired else [
        [event for key, notes in parts.items() if 32 <= key[2] <= 39 for event in notes],
        [event for key, notes in parts.items() if key != lead_key and key[1] != 9
         and not 32 <= key[2] <= 39 for event in notes],
    ]
    for role, notes in enumerate(role_notes):
        for pos, _, _ in notes:
            if 0 <= pos < slots * STEPS:
                channels[pos // STEPS, role, pos % STEPS] = 1
    for key, notes in parts.items():
        if key[1] == 9:
            for pos, pitch, _ in notes:
                drum = gm_to_class(pitch)
                if 0 <= pos < slots * STEPS and drum in DRUM_ROLES:
                    channels[pos // STEPS, 2 + DRUM_ROLES.index(drum), pos % STEPS] = 1
    melody = np.zeros(slots, dtype=np.float32)
    for pos, _, _ in lead:
        if 0 <= pos < slots * STEPS:
            melody[pos // STEPS] += 1 / STEPS
    active_roles = channels.any(axis=(0, 2))
    density = channels[:, active_roles].mean(axis=(1, 2)) if active_roles.any() else melody
    profile = activity_profile(0.82 * density + 0.18 * np.minimum(melody, 1))
    if source is not None and lead_key is not None:
        accent = defaultdict(list)
        for start, _, _, velocity in track_pitch_events(source, lead_key):
            accent[start // (2 * source.ticks_per_beat)].append(velocity)
        center = np.median([v for values in accent.values() for v in values]) if accent else 90
        accents = [np.clip((np.mean(accent[i]) - center) / 127, -0.2, 0.2) if i in accent else 0
                   for i in range(slots)]
        profile[:, 1] += 0.3 * np.asarray(accents)
    return profile


def silent_slots(parts, slots):
    sounding = np.zeros(slots, dtype=bool)
    for notes in parts.values():
        for pos, _, duration in notes:
            sounding[pos // STEPS:(pos + duration - 1) // STEPS + 1] = True
    return set(np.flatnonzero(~sounding))


def source_harmony(source, parts, lead_key, slots, *, use_markers=True):
    marked = {}
    if use_markers:
        for track in source.tracks:
            tick = 0
            for msg in track:
                tick += msg.time
                if msg.type == "marker":
                    chord = parse_chord(msg.text)
                    if chord or CHORD_MARKER.fullmatch(msg.text.strip()) or msg.text.strip() in {"N", "NC", "N.C.", "X"}:
                        marked[round(tick / (2 * source.ticks_per_beat))] = chord
    times = sorted(marked)
    accompaniment = [n for key, notes in parts.items() if key != lead_key and key[1] != 9 for n in notes]
    bass = [n for key, notes in parts.items() if key[1] != 9 and 32 <= key[2] <= 39 for n in notes]
    candidates = [(root, tones) for root in range(12) for tones in TEMPLATES]
    masks = np.zeros((len(candidates), 12), dtype=np.float32)
    for i, (root, tones) in enumerate(candidates):
        masks[i, [(root + tone) % 12 for tone in tones]] = 1
    roots = np.array([root for root, _ in candidates])
    sizes = masks.sum(axis=1)
    # Accumulate bounded note overlaps once, even for a long arrangement.
    def histograms(notes):
        rows = np.zeros((slots, 12), dtype=np.float32)
        for pos, pitch, duration in notes:
            for slot in range(pos // STEPS, min(slots, (pos + duration - 1) // STEPS + 1)):
                rows[slot, pitch % 12] += min(pos + duration, (slot + 1) * STEPS) - max(pos, slot * STEPS)
        return rows
    harmony_hist = histograms(accompaniment)
    bass_hist = histograms(bass)
    result = []
    for slot, hist in enumerate(harmony_hist):
        index = bisect_right(times, slot) - 1
        if index >= 0 and marked[times[index]] is not None:
            result.append(marked[times[index]])
            continue
        if hist.sum() < 4 or np.count_nonzero(hist >= hist.max() * 0.12) < 2:
            result.append(None)
            continue
        normalized = hist / hist.sum()
        present = (normalized >= 0.065).astype(np.float32)
        low = bass_hist[slot]
        scores = masks @ normalized - 0.07 * (sizes - masks @ present)
        if low.any():
            scores += 0.32 * low[roots] / low.sum()
        order = np.argsort(scores)
        best = int(order[-1])
        root, tones = candidates[best]
        different = next(index for index in reversed(order) if roots[index] != root)
        if masks[best] @ normalized < 0.62 or scores[best] - scores[different] < 0.025:
            result.append(None)
            continue
        inversion = int(low.argmax()) if low.any() and (int(low.argmax()) - root) % 12 in tones else root
        result.append(SourceChord(root, tones, inversion, "estimated"))
    return result


class CharacterGroove(nn.Module):
    """Learn how strongly style-specific rhythm responds to a source activity profile."""

    def __init__(self, *, style_residual=False):
        super().__init__()
        self.sensitivity = nn.Parameter(torch.full((3, 5), -0.9))
        self.context = nn.Sequential(nn.Linear(PROFILE_CHANNELS + 2, 24), nn.GELU(), nn.Linear(24, 5))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.style_steps = nn.Parameter(torch.zeros(3, 5, STEPS)) if style_residual else None

    def forward(self, logits, profile, styles):
        tags = F.one_hot(styles, 3).to(profile.dtype)[:, None].expand(-1, profile.shape[1], -1)
        # Positive response keeps quieter sections quieter when other inputs are fixed.
        gain = F.softplus(self.sensitivity[styles])[:, None]
        contrast = profile[..., 1:2]
        shift = 4 * gain * contrast + self.context(torch.cat((profile[..., :1], profile[..., 2:], tags), dim=-1))
        result = logits + shift[..., None]
        if self.style_steps is not None:
            result = result + self.style_steps[styles, None]
        return result


class JointGroove(nn.Module):
    """Refine five independent attack logits into 32 joint attack states."""

    def __init__(self):
        super().__init__()
        self.reference = CharacterGroove()
        self.reference.requires_grad_(False)
        patterns = ((torch.arange(32)[:, None] >> torch.arange(5)) & 1).float()
        self.register_buffer("patterns", patterns, persistent=False)
        # Context spans adjacent sixteenth notes, including across beats.
        self.decoder = nn.Sequential(
            nn.Conv1d(13, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=8, dilation=4), nn.GELU(),
            nn.Conv1d(48, 32, 1),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def joint_logits(self, logits, profile, styles):
        local = self.reference(logits, profile, styles).transpose(-1, -2)
        batch, slots, steps, _ = local.shape
        phase = torch.arange(slots * steps, device=logits.device, dtype=logits.dtype) * (2 * torch.pi / 16)
        meter = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(1, slots, steps, 2)
        tags = F.one_hot(styles, 3).to(logits.dtype)[:, None, None, :].expand(-1, slots, steps, -1)
        features = torch.cat((local, profile[:, :, None, :].expand(-1, -1, steps, -1),
                              tags, meter.expand(batch, -1, -1, -1)), dim=-1)
        correction = self.decoder(features.flatten(1, 2).transpose(1, 2))
        correction = correction.transpose(1, 2).unflatten(1, (slots, steps))
        return local @ self.patterns.T + correction

    def forward(self, logits, profile, styles):
        # Keep the regular MIDI decoder compatible with the existing threshold interface.
        probabilities = self.joint_logits(logits, profile, styles).softmax(-1) @ self.patterns
        return torch.logit(probabilities.clamp(1e-6, 1 - 1e-6)).transpose(-1, -2)


def load_character_adapter(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = JointGroove() if "decoder.0.weight" in state else CharacterGroove(style_residual="style_steps" in state)
    model.load_state_dict(state)
    return model.eval()


def decode_joint_attacks(scores, patterns, budgets):
    """Maximize pattern likelihood with a fixed attack count in each half-bar."""
    sizes = patterns.sum(axis=-1).astype(int)
    by_size = [np.flatnonzero(sizes == count) for count in range(patterns.shape[1] + 1)]
    result = []
    for slot_scores, budget in zip(scores, budgets):
        steps = len(slot_scores)
        best = np.stack([ids[slot_scores[:, ids].argmax(axis=1)] for ids in by_size], axis=-1)
        values = np.take_along_axis(slot_scores, best, axis=1)
        totals = np.full(budget + 1, -np.inf)
        totals[0] = 0
        back = np.zeros((steps, budget + 1), dtype=np.int8)
        for step, choices in enumerate(values):
            updated = np.full_like(totals, -np.inf)
            for count, value in enumerate(choices[:budget + 1]):
                options = totals[:budget + 1 - count] + value
                improve = options > updated[count:]
                updated[count:][improve] = options[improve]
                back[step, count:][improve] = count
            totals = updated
        selected = []
        left = budget
        for step in reversed(range(steps)):
            count = back[step, left]
            selected.append(best[step, count])
            left -= count
        result.append(patterns[selected[::-1]].T)
    return np.stack(result)


def preserve_midi_expression(path, source, lead_key, bars, profile, tempo_override=None):
    generated = MidiFile(path)
    limit = bars * 4 * source.ticks_per_beat
    ticks = source.ticks_per_beat
    tempo = {0: bpm2tempo(tempo_override or 120)}
    keys = {}
    for track in source.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if tick < limit and msg.type == "key_signature":
                keys[tick] = msg.key
            elif tick < limit and msg.type == "set_tempo" and tempo_override is None:
                tempo[tick] = msg.tempo
    conductor = [(0, MetaMessage("time_signature"))]
    conductor.extend((tick, MetaMessage("set_tempo", tempo=value)) for tick, value in tempo.items())
    conductor.extend((tick, MetaMessage("key_signature", key=value)) for tick, value in keys.items())

    def track_from(events, name=None):
        track = MidiTrack()
        if name:
            track.name = name
        clock = 0
        for tick, msg in sorted(events, key=lambda item: item[0]):
            track.append(msg.copy(time=tick - clock))
            clock = tick
        track.append(MetaMessage("end_of_track", time=limit - clock))
        return track

    output = MidiFile(ticks_per_beat=ticks, charset=source.charset)
    output.tracks.append(track_from(conductor))
    for track in generated.tracks[1:]:
        events = []
        if track.name == "lead":
            channel = CHANNELS["lead"]
            # Retain the cover instrument while copying exact source note events.
            events.append((0, Message("program_change", channel=channel, program=30)))
            for start, end, note, velocity in track_pitch_events(source, lead_key):
                if start < limit:
                    events.append((start, Message("note_on", channel=channel, note=note, velocity=velocity)))
                    events.append((min(end, limit), Message("note_off", channel=channel, note=note)))
        else:
            position = 0
            for msg in track:
                position += msg.time
                if msg.is_meta:
                    continue
                tick = min(limit, round(position * ticks / TICKS_PER_BEAT))
                if msg.type == "note_on" and msg.velocity:
                    slot = min(len(profile)-1, tick // (2 * ticks))
                    velocity = int(np.clip(84 + 34 * profile[slot, 1] + 9 * profile[slot, 2], 48, 123))
                    msg = msg.copy(velocity=velocity)
                events.append((tick, msg))
        output.tracks.append(track_from(events, track.name))
    output.save(path)
