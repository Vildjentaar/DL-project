"""Learn two-bar rhythm guitar continuations and reuse them at musical returns."""

import numpy as np
import torch
from torch import nn

from .band_plan import STEPS

PHRASE_SLOTS = 4
PHRASE_STEPS = PHRASE_SLOTS * STEPS


class RiffContinuation(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(1), nn.Linear(5*PHRASE_STEPS, 160),
                                    nn.GELU(), nn.LayerNorm(160), nn.Linear(160, 96),
                                    nn.GELU(), nn.Linear(96, PHRASE_STEPS))

    def forward(self, features):
        return self.layers(features)


def riff_features(onsets, chords, kick, preceding, style):
    changes = np.zeros_like(onsets, dtype=np.float32)
    changes[..., 1:, 0] = (chords[..., 1:] != chords[..., :-1]) & (
        (chords[..., 1:] >= 0) & (chords[..., :-1] >= 0))
    metal = np.broadcast_to((np.asarray(style) == 2)[..., None, None], onsets.shape)
    return np.stack((onsets, changes, kick, preceding, metal), axis=-3).reshape(
        *onsets.shape[:-2], 5, PHRASE_STEPS).astype(np.float32)


def load_riff_model(path):
    model = RiffContinuation()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def phrase_matches(notes, harmony, profile, rests):
    """Find a strong returning phrase even if pitch transcription misses some notes."""
    length = len(harmony)
    pitch = np.zeros((length, 12), dtype=np.float32)
    onset = np.zeros((length, STEPS), dtype=np.float32)
    for position, note, duration in notes:
        if not 0 <= position < length*STEPS:
            continue
        onset[position//STEPS, position % STEPS] = 1
        end = min(length*STEPS, position+duration)
        for step in range(position, end):
            pitch[step//STEPS, note % 12] += 1
    roots = np.asarray(harmony)//3
    width = PHRASE_SLOTS
    # Leave the final held chord and the ending slot available to the base arranger.
    starts = [i for i in range(0, length-width, 2)
              if not any(slot in rests for slot in range(i, i+width))
              and onset[i:i+width].sum() >= 3]
    sections = {i: float(profile[i:i+width, 0].mean()) for i in starts}
    floors = float(np.quantile(profile[:, 0], 0.45))
    groups = []
    for left in starts:
        if sections[left] < floors:
            continue
        matches = []
        for right in starts:
            if right-left < width*2 or sections[right] < floors:
                continue
            if abs(sections[left]-sections[right]) > 0.16:
                continue
            a = slice(left, left+width)
            b = slice(right, right+width)
            differences = (roots[b]-roots[a]) % 12
            shift = int(np.bincount(differences, minlength=12).argmax())
            harmony_match = float(np.mean(differences == shift))
            if harmony_match < 0.75:
                continue
            source, other = pitch[a], np.roll(pitch[b], -shift, axis=-1)
            norms = np.linalg.norm(source, axis=-1)*np.linalg.norm(other, axis=-1)
            both = norms > 0
            if both.sum() < 2:
                continue
            pitch_match = float(np.mean((source*other).sum(-1)[both]/norms[both]))
            rhythm_a = onset[a].reshape(4, 4, 2).max(-1)
            rhythm_b = onset[b].reshape(4, 4, 2).max(-1)
            rhythm_match = 2*(rhythm_a*rhythm_b).sum() / (rhythm_a.sum()+rhythm_b.sum())
            similarity = 0.50*pitch_match + 0.33*harmony_match + 0.17*rhythm_match
            if pitch_match >= 0.49 and similarity >= 0.62:
                matches.append((right, float(similarity), shift))
        if matches:
            # Avoid choosing both halves of overlapping instances of the same riff.
            chosen = []
            for match in sorted(matches, key=lambda m: (-m[1], m[0])):
                if all(abs(match[0]-other[0]) >= width for other in chosen):
                    chosen.append(match)
            score = np.mean([row[1] for row in chosen]) + 0.24*sections[left] + 0.055*len(chosen)
            groups.append((score, left, sorted(chosen)))
    if not groups:
        return None
    _, first, returns = max(groups, key=lambda group: (group[0], -group[1]))
    return first, returns, onset, pitch.any(axis=1)


def instrumental_return(voiced, profile, rests, first, returns):
    """Find room after a vocal phrase and before the next sustained vocal entry."""
    width = PHRASE_SLOTS
    riff_starts = [first, *(slot for slot, _, _ in returns)]
    floor = float(np.quantile(profile[:, 0], 0.40))
    candidates = []
    for slot in range(first+width, len(voiced)-width-1, 2):
        if any(i in rests for i in range(slot, slot+width)):
            continue
        if any(abs(slot-riff) < width for riff in riff_starts):
            continue
        if voiced[slot:slot+width].sum() > 1:
            continue
        earlier = voiced[max(0, slot-12):slot]
        later = voiced[slot+width:slot+width+12]
        if earlier.sum() < 2 or later.sum() < 2:
            continue
        energy = float(profile[slot:slot+width, 0].mean())
        if energy >= floor:
            candidates.append((energy, slot))
    return max(candidates, default=(0.0, None))[1]


@torch.inference_mode()
def apply_riff(model, notes, harmony, groove, profile, rests, style, thresholds):
    selection = phrase_matches(notes, harmony, profile, rests)
    if selection is None:
        return groove, []
    first, returns, onset, voiced = selection
    width = PHRASE_SLOTS
    destination = slice(first, first+width)
    previous = np.zeros((width, STEPS), dtype=np.float32)
    count = min(first, width)
    if count:
        previous[-count:] = groove[first-count:first, 1] >= thresholds[1]
    condition = riff_features(onset[destination], np.asarray(harmony)[destination],
                              groove[destination, 2] >= thresholds[2], previous,
                              2 if style == "metal" else 1)
    scores = model(torch.from_numpy(condition[None]))[0].numpy().reshape(width, STEPS)
    old = groove[destination, 1] >= thresholds[1]
    budget = int(np.clip(old.sum(), 6, 17))
    # Reserve bar anchors and choose a shared phrase under the original density budget.
    scores += 0.30*old
    scores[::2, 0] += 5
    chosen = np.argsort(scores.ravel(), kind="stable")[-budget:]
    pattern = np.zeros(PHRASE_STEPS, dtype=np.float32)
    pattern[chosen] = 1.0
    output = groove.copy()
    output[destination, 1] = pattern.reshape(width, STEPS)
    metadata = []
    for right, similarity, shift in returns:
        output[right:right+width, 1] = pattern.reshape(width, STEPS)
        metadata.append({"bar": right//2+1, "returns_to_bar": first//2+1,
                         "melodic_similarity": round(similarity, 3), "transpose": shift,
                         "riff_attack_steps": np.flatnonzero(pattern).tolist()})
    variant_start = instrumental_return(voiced, profile, rests, first, returns)
    if variant_start is not None:
        section = slice(variant_start, variant_start+width)
        condition = riff_features(onset[section], np.asarray(harmony)[section],
                                  groove[section, 2] >= thresholds[2], pattern.reshape(width, STEPS),
                                  2 if style == "metal" else 1)
        scores = model(torch.from_numpy(condition[None]))[0].numpy()
        scores[[0, 16]] += 5
        ranked = chosen[np.argsort(scores[chosen], kind="stable")]
        variant = np.zeros_like(pattern)
        variant[ranked[-max(4, round(0.60*budget)):]] = 1
        output[section, 1] = variant.reshape(width, STEPS)
        metadata.append({"bar": variant_start//2+1, "returns_to_bar": first//2+1,
                         "variant": "instrumental", "riff_attack_steps": np.flatnonzero(variant).tolist()})
    return output, sorted(metadata, key=lambda item: item["bar"])
