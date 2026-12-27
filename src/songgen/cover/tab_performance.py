"""Predict playable strings and tab articulations from a local note phrase."""

import numpy as np
import torch
from torch import nn

TUNING = (64, 59, 55, 50, 45, 40)
TECHNIQUES = ("palm_mute", "hammer", "slide", "let_ring")


def features(notes, tuning):
    starts, ends, pitches = np.asarray(notes, dtype=np.float32).T
    pads = np.pad(pitches, 2, mode="edge")
    local = [np.clip((pads[j:j+len(pitches)]-pitches)/12, -2, 2) for j in (0, 1, 3, 4)]
    gaps = np.diff(starts)
    inputs = np.column_stack(((pitches-58)/18, *local,
                              np.minimum(2, np.r_[4, gaps]/8),
                              np.minimum(2, np.r_[gaps, 4]/8), np.minimum(2, (ends-starts)/8),
                              np.broadcast_to((np.asarray(tuning)-TUNING)/6, (len(pitches), 6))))
    frets = pitches[:, None] - tuning
    return inputs.astype(np.float32), (frets >= 0) & (frets <= 24)


class TabPerformance(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(14, 96), nn.GELU(), nn.LayerNorm(96),
                                    nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 10))

    def forward(self, inputs, playable):
        out = self.layers(inputs)
        return out[..., :6].masked_fill(~playable, -10000), out[..., 6:]


def load_tab_performance(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = TabPerformance()
    model.load_state_dict(state["weights"])
    return model.eval(), state["thresholds"], state.get("string_prior", 0.0)


@torch.inference_mode()
def annotate(model, phrase):
    net, thresholds, string_prior = model
    x, playable = features([note[:3] for note in phrase], TUNING)
    strings, techniques = net(torch.from_numpy(x), torch.from_numpy(playable))
    low_fret = playable.argmax(axis=1)
    strings[np.arange(len(phrase)), low_fret] += string_prior
    frets = np.asarray([note[2] for note in phrase])[:, None]-TUNING
    costs = -strings.log_softmax(-1).numpy()
    path = []
    cumulative = costs[0]
    for old, current, score in zip(frets, frets[1:], costs[1:]):
        travel = np.maximum(0, np.abs(old[:, None]-current)-3)*0.22
        candidates = cumulative[:, None]+travel
        best = candidates.argmin(axis=0)
        path.append(best)
        cumulative = score+candidates[best, np.arange(6)]
    string = int(cumulative.argmin())
    sequence = [string]
    for previous in reversed(path):
        string = int(previous[string])
        sequence.append(string)
    techniques = techniques.sigmoid().numpy()
    return [(string+1, int(frets[i, string]), tuple(name for tag, name in enumerate(TECHNIQUES)
                                                   if techniques[i, tag] >= thresholds[tag]))
            if playable[i].any() else (None, None, ())
            for i, string in enumerate(sequence[::-1])]
