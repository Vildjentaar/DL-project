"""Predict how a monophonic electric-guitar phrase moves across the beat."""

import numpy as np
import torch
from torch import nn

GAPS = np.array([1, 2, 3, 4, 6, 8, 12, 16])


def rhythm_features(times, pitches):
    intervals = np.clip(np.diff(pitches[-4:]), -12, 12)/12
    gaps = np.log2(np.clip(np.diff(times[-4:]), 1, 16))/4
    phase = times[-1]*np.pi/8
    return np.asarray([*intervals,*gaps,np.sin(phase),np.cos(phase)],dtype=np.float32)


class LeadRhythm(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(8,48),nn.LayerNorm(48),nn.GELU(),
                         nn.Linear(48,32),nn.GELU(),nn.Linear(32,len(GAPS)))


@torch.inference_mode()
def run_steps(model, positions, pitches, run, landing, allowed):
    """Use learned rhythm preferences while reserving space for a held cadence."""
    beam = [(0.0,[run])]
    count = len(allowed)
    for i in range(1,count):
        contexts = np.stack([rhythm_features(positions+times,pitches[:len(positions)+len(times)])
                             for _,times in beam])
        logits = model(torch.from_numpy(contexts)).log_softmax(-1).numpy()
        candidates = []
        remaining = count-i-1
        for (score,times), row in zip(beam,logits):
            for gap,logit in zip(GAPS[:4],row[:4]):
                time = times[-1]+int(gap)
                room = landing-2-time
                if not remaining <= room <= 4*remaining+3:
                    continue
                cost = 0.28*abs(time-run-allowed[i])
                candidates.append((score+float(logit)-cost,[*times,time]))
        if not candidates:
            return list(allowed)
        beam = sorted(candidates, key=lambda item:item[0], reverse=True)[:10]
    return [time-run for time in beam[0][1]]
