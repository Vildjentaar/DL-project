"""Learn how lead guitar phrases continue a known melodic idea."""

import numpy as np
import torch
from torch import nn

RADIUS = 12


def features(seed, history, index):
    anchor = seed[0]
    trail = ([history[0]]*4 + list(history))[-4:]
    return np.asarray([*(np.clip(np.diff(seed), -12, 12)/12),
                       *(np.clip(np.asarray(trail)-anchor, -24, 24)/12),
                       index/3], dtype=np.float32)


class MotifContinuation(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(8, 80), nn.GELU(), nn.LayerNorm(80),
                                     nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 25))

    def forward(self, x):
        return self.network(x)


def load_motif(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(key in state for key in ("reference","harmonic_weights","joint_weights")):
        return state
    model = MotifContinuation()
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def develop(model, seed, positions, harmony):
    """Decode a connected phrase, preferring a chord tone at the cadence."""
    if isinstance(model, dict) and "harmonic_weights" in model:
        from .harmonic_motif import develop as harmonic_develop

        return harmonic_develop(model, seed, positions, harmony)
    if isinstance(model, dict):
        reference = model["reference"]
        intervals = torch.from_numpy(np.diff(seed).astype(np.float32))
        scale = model["reference_scale"]
        d = ((reference-intervals).abs()*scale).sum(-1)
        endings = model["endings"]
        _, indices = torch.topk(d, min(len(d), max(36, int(model["neighbors"]))), largest=False)
        candidates = []
        for idx in indices.tolist():
            pitch = seed[-1]
            notes = []
            for delta in endings[idx].tolist():
                pitch += int(delta)
                notes.append(pitch)
            if min(notes) < 48 or max(notes) > 72 or len(set(notes)) < 2:
                continue
            timing = positions
            if "rhythm" in model:
                rhythm = model["rhythm"][idx].tolist()
                if rhythm[-1] > 0:
                    offsets = [round(value*24/rhythm[-1]) for value in rhythm]
                    # Keep enough room to articulate each note when stretched.
                    offsets[1] = min(18,max(3,offsets[1]))
                    offsets[2] = min(21,max(offsets[1]+3,offsets[2]))
                    timing = [positions[0]+offset for offset in offsets]
            chord = harmony[timing[-1]//8]
            tones = {(chord["root"]+offset) % 12 for offset in chord["intervals"]}
            score = float(d[idx]) + 5*(notes[-1]%12 not in tones)
            score += 2.0*(len(set(notes)) < 3)
            score += sum(1.3*(a == b == c) for a,b,c in zip(notes,notes[1:],notes[2:]))
            score += sum(0.6*(p % 12 not in {
                (harmony[onset//8]["root"]+v)%12 for v in harmony[onset//8]["intervals"]})
                         for p,onset in zip(notes,timing))
            candidates.append((score, list(zip(timing,notes))))
        return min(candidates,key=lambda item:item[0])[1] if candidates else []
    beam = [(0.0, [])]
    intervals = np.arange(-RADIUS, RADIUS+1)
    for i, position in enumerate(positions):
        histories = [seed+notes for _, notes in beam]
        contexts = np.stack([features(seed, history, i) for history in histories])
        scores = model(torch.from_numpy(contexts)).log_softmax(-1).numpy()
        chord = harmony[position//8]
        tones = {(chord["root"]+offset) % 12 for offset in chord["intervals"]}
        candidates = []
        for (score, notes), history, row in zip(beam, histories, scores):
            for delta, weight in zip(intervals, row):
                pitch = history[-1]+int(delta)
                if not 48 <= pitch <= 72:
                    continue
                if i == 3 and pitch % 12 not in tones:
                    continue
                penalty = 0.16*max(0, abs(delta)-5)
                penalty += 0.45*(pitch % 12 not in tones)
                penalty += 1.2*(len(history) >= 2 and history[-2] == history[-1] == pitch)
                candidates.append((score+float(weight)-penalty, notes+[pitch]))
        if not candidates:
            return []
        beam = sorted(candidates, key=lambda row: row[0], reverse=True)[:12]
    return list(zip(positions,beam[0][1]))
