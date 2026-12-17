"""Advance a guitar phrase with a joint onset-and-pitch event model."""

import numpy as np
import torch
from torch import nn

from .harmonic_motif import HarmonicMotif, conditioned_features
from .motif_continuation import RADIUS, features

MAX_GAP = 12


def timing_features(seed, history, times, step, change):
    intervals = np.diff(times)
    recent = ([4]*3+intervals.tolist())[-3:]
    phase = times[-1] % 16 / 16 * 2*np.pi
    return np.r_[features(seed,history,step), intervals[:3]/12, np.asarray(recent)/12,
                 np.sin(phase),np.cos(phase),change/12].astype(np.float32)


class JointMotif(nn.Module):
    def __init__(self):
        super().__init__()
        self.onset = nn.Sequential(nn.Linear(17,96),nn.LayerNorm(96),nn.GELU(),
                                   nn.Linear(96,64),nn.GELU(),nn.Linear(64,MAX_GAP))
        self.pitch = HarmonicMotif()

    def forward(self, timing, tonal):
        return self.onset(timing),self.pitch(tonal)


@torch.inference_mode()
def develop(state, seed, seed_times, finish, harmony):
    model = JointMotif()
    model.load_state_dict(state["joint_weights"])
    model.eval()

    def tones(time):
        chord = harmony[time//8]
        return {(chord["root"]+interval)%12 for interval in chord["intervals"]}

    start = seed_times[-1]
    beam = [(0., [], [])]
    for step in range(4):
        inputs = []
        for _,pitches,timing in beam:
            history = seed_times+timing
            current = history[-1]
            now = tones(current)
            change = next((gap for gap in range(1,MAX_GAP+1)
                           if current+gap<finish and tones(current+gap)!=now), MAX_GAP)
            inputs.append(timing_features(seed,seed+pitches,history,step,change))
        gap_scores = model.onset(torch.from_numpy(np.stack(inputs))).log_softmax(-1).numpy()
        options = []
        for (score,pitches,timing), row in zip(beam,gap_scores):
            previous = timing[-1] if timing else start
            history = seed+pitches
            for gap in range(1,MAX_GAP+1):
                position = previous+gap
                remaining = 3-step
                if position+remaining*3 >= finish or (step==0 and gap<3):
                    continue
                if position+remaining*MAX_GAP<finish-11:
                    continue
                angles = tones(position)
                context = conditioned_features(seed,history,step,position,previous,angles)
                options.append((score+float(row[gap-1]),pitches,timing,position,angles,context))
        if not options:
            return []
        logits = model.pitch(torch.from_numpy(np.stack([row[-1] for row in options])))
        scores = logits.log_softmax(-1).numpy()
        if state.get("pitch_policy") == "median":
            medians = (logits.softmax(-1).cumsum(-1)<0.5).sum(-1).numpy()
            scores -= 0.26*np.abs(np.arange(25)[None,:]-medians[:,None])
        candidates = []
        for (cost,pitches,timing,position,chord,_), row in zip(options,scores):
            base = pitches[-1] if pitches else seed[-1]
            for delta,score in enumerate(row,-RADIUS):
                pitch = base+delta
                if not 48<=pitch<=70 or (step==3 and pitch%12 not in chord):
                    continue
                penalty = 0.22*max(0,abs(delta)-5)+0.40*(delta==0)
                penalty += 1.2*(len(pitches)>=2 and pitches[-2]==pitches[-1]==pitch)
                candidates.append((cost+float(score)-penalty,pitches+[pitch],timing+[position]))
        if not candidates:
            return []
        beam = sorted(candidates,key=lambda row:row[0],reverse=True)[:12]
    return list(zip(beam[0][2],beam[0][1]))
