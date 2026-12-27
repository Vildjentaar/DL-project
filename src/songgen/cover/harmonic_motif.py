"""Condition a melodic answer on the source motif, rhythm and sounding chord."""

import numpy as np
import torch
from torch import nn

from .motif_continuation import RADIUS, features


def conditioned_features(seed, history, index, position, previous, chord_tones):
    reference = history[-1]
    tones = np.zeros(12, dtype=np.float32)
    for pitch in chord_tones:
        tones[(pitch-reference) % 12] = 1
    phase = (position % 16)/16*2*np.pi
    return np.r_[features(seed,history,index), float(np.clip((position-previous)/8,0,3)),
                 np.sin(phase),np.cos(phase),tones].astype(np.float32)


class HarmonicMotif(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(23, 112), nn.LayerNorm(112), nn.GELU(),
                                    nn.Linear(112,80), nn.GELU(), nn.Linear(80,25))

    def forward(self, inputs):
        return self.layers(inputs)


@torch.inference_mode()
def develop(model, seed, positions, harmony):
    network = HarmonicMotif()
    network.load_state_dict(model["harmonic_weights"])
    network.eval()
    beam = [(0.0, [])]
    for i, position in enumerate(positions):
        chord = harmony[position//8]
        tones = {(chord["root"]+shift)%12 for shift in chord["intervals"]}
        previous = positions[i-1] if i else position-6
        x = np.stack([conditioned_features(seed,seed+notes,i,position,previous,tones)
                      for _,notes in beam])
        scores = network(torch.from_numpy(x)).log_softmax(-1).numpy()
        candidates = []
        for (cost,notes), row in zip(beam,scores):
            base = notes[-1] if notes else seed[-1]
            for delta, score in enumerate(row, -RADIUS):
                pitch = base+delta
                if not 48 <= pitch <= 70 or (i == 3 and pitch%12 not in tones):
                    continue
                penalty = 0.2*max(0,abs(delta)-5) + 0.65*(delta==0)
                penalty += 1.5*(len(notes)>=2 and notes[-2]==notes[-1]==pitch)
                candidates.append((cost+float(score)-penalty,notes+[pitch]))
        if not candidates:
            return []
        beam = sorted(candidates,key=lambda item:item[0],reverse=True)[:10]
    return list(zip(positions,beam[0][1]))
