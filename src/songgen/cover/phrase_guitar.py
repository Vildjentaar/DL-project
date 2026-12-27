"""Four-bar rhythm-guitar continuation and ringing-voicing planner."""

import numpy as np
import torch
from torch import nn

STEPS = 64
HALF = 32


def context(seed, density):
    context = np.zeros((STEPS, 5), dtype=np.float32)
    context[:HALF, :3] = seed
    grid = np.arange(STEPS)
    context[:, 3] = np.where(grid % 16 == 0, 1, np.where(grid % 4 == 0, 0.5, 0))
    context[:, 4] = density
    return context


class PhraseGuitar(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.GRU(5, 48, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, x):
        return self.output(self.encode(x)[0])[:, HALF:]


def load_phrase(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PhraseGuitar()
    model.load_state_dict(state["weights"])
    return model.eval(), state.get("attack_prior")


@torch.inference_mode()
def continue_phrase(model, seed, density):
    net, prior = model
    logits = net(torch.from_numpy(context(seed, density)[None]))[0].sigmoid().numpy()
    if prior is None:
        logits[:, 0] = seed[:, 0]
        return logits
    count = int(np.clip(round(density*HALF), 4, 14))
    # Give the continuation a downbeat and avoid consecutive sixteenth-note
    # repetitions unless the rest of the phrase also has that density.
    score = logits[:, 0] + prior*seed[:, 0]
    score[0] += 1
    score[16] += 0.30
    active = np.zeros(HALF, dtype=bool)
    for _ in range(count):
        index = int(np.argmax(score))
        active[index] = True
        score[index] = -10
        score[max(0, index-1):min(HALF, index+2)] -= 0.12
    result = logits.copy()
    result[:, 0] = active
    return result


def section_guitars(model, profile, rests, riff_returns, melody, rhythm_steps):
    """Generate full guitar sentences in source-active windows around motif entries."""
    bars = len(profile)//2
    quiet = float(np.quantile(profile[:, 0], 0.40))
    requested = {entry["bar"]-1 for entry in riff_returns}
    requested.update(entry["returns_to_bar"]-1 for entry in riff_returns)
    if not requested and bars >= 4:
        requested.add(max(range(bars-3), key=lambda bar: float(profile[bar*2:bar*2+8, 0].mean())))
    used = set()
    rhythm = set(rhythm_steps)
    lead_steps = {position for position, _, _ in melody}
    sections = []
    for bar in sorted(requested):
        start = bar*16
        if bar+4 > bars or any(slot in rests or slot in used for slot in range(bar*2, bar*2+8)):
            continue
        activity = float(profile[bar*2:bar*2+8, 0].mean())
        if activity < quiet*0.85:
            continue
        seed = np.zeros((HALF, 3), dtype=np.float32)
        for local in range(HALF):
            if (start+local in rhythm and local % 2 == 0) or local % 8 == 0:
                seed[local] = (1, 0.55 if local % 4 == 0 else 0.25, float(local % 4 == 0))
        if seed[:, 0].sum() > 13:
            for local in np.flatnonzero(seed[2::4, 0])*4+2:
                if start+int(local) not in lead_steps and seed[:, 0].sum() > 12:
                    seed[local] = 0
        target_density = float(np.clip(seed[:, 0].mean(), 0.22, 0.41))
        continuation = continue_phrase(model, seed, target_density)
        full = np.concatenate((seed, continuation))
        attacks = np.flatnonzero(full[:, 0] > 0.5)
        lines = []
        for pos, following in zip(attacks, [*attacks[1:], STEPS]):
            # Open supporting accents ring until at least the next meaningful
            # event when the tab model indicates a sustained chord.
            chord = pos % 8 == 0 or full[pos, 2] >= 0.47
            length = max(1, round(full[pos, 1]*9))
            if chord:
                length = max(3, length)
            stop = min(int(following), int(pos)+length)
            lines.append((start+int(pos), start+stop, chord))
        used.update(range(bar*2, bar*2+8))
        sections.append((bar+1, lines))
    return sections
