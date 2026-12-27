"""Learn bar-level musical phrase boundaries from annotated melody and harmony."""

import numpy as np
import torch
from torch import nn


def bar_features(notes,chords,bars,steps=16):
    melody=np.zeros((bars,12),dtype=np.float32)
    rhythm=np.zeros((bars,steps),dtype=np.float32)
    harmony=np.zeros_like(melody)
    for start,end,pitch in notes:
        if 0<=start<bars*steps:
            rhythm[start//steps,start%steps]=1
        for pos in range(max(0,start),min(bars*steps,end)):
            melody[pos//steps,pitch%12]+=1/steps
    for start,end,tones in chords:
        for pos in range(max(0,start),min(bars*steps,end)):
            for pitch in tones:
                harmony[pos//steps,pitch%12]+=1/steps
    occupancy=melody.sum(1)
    density=rhythm.mean(1)
    pool=np.column_stack((melody,rhythm,harmony))
    values=[]
    for index in range(bars):
        left=pool[max(0,index-3):index]
        right=pool[index:index+3]
        novelty=np.mean(np.abs(left.mean(0)-right.mean(0))) if len(left) else 0.
        angles=0.
        if index>=4:
            current=pool[index:min(bars,index+2)]
            matches=[np.abs(current-pool[ref:ref+len(current)]).mean()
                     for ref in range(index-3) if ref+len(current)<=index]
            angles=min(matches,default=0.)
        values.append((occupancy[index],density[index],novelty,angles,
                       index/max(1,bars-1),float(index%2==0),float(index%4==0),float(index%8==0)))
    return np.column_stack((pool,np.asarray(values))).astype(np.float32)


class SectionBoundaries(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv1d(48,64,5,padding=2),nn.GELU(),nn.Conv1d(64,64,5,padding=2),nn.GELU(),nn.Conv1d(64,1,1))

    def forward(self,x):
        return self.layers(x.transpose(1,2)).squeeze(1)


class HierarchicalBoundaries(nn.Module):
    """Predict both a phrase start and a change of annotated motif."""

    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv1d(48,64,5,padding=2),nn.GELU(),
                                   nn.Conv1d(64,64,5,padding=2),nn.GELU())
        self.phrase=nn.Conv1d(64,1,1)
        self.change=nn.Sequential(nn.Conv1d(64,32,5,padding=2),nn.GELU(),nn.Conv1d(32,1,1))

    def forward(self,x):
        hidden=self.encoder(x.transpose(1,2))
        return torch.cat((self.phrase(hidden),self.change(hidden)),dim=1).transpose(1,2)

    def change_probability(self, features):
        probabilities = self(features).sigmoid()
        return probabilities[..., 1] * (0.5 + 0.5 * probabilities[..., 0])


def recurrence_features(features):
    """Describe repeating blocks at several scales using the whole song."""
    bars = len(features)
    positions = np.arange(bars)
    channels = []
    for block in (features[:, :12], features[:, 12:28], features[:, 28:40]):
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        normal = block / np.maximum(norms, 1e-6)
        similarity = normal @ normal.T
        silent = norms[:, 0] < 1e-6
        similarity += silent[:, None] & silent[None, :]
        for size in (2, 4, 8):
            starts = np.maximum(positions - size, 0)
            ends = np.minimum(positions + size, bars)
            integral = np.pad(similarity, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

            def mean(a, b, c, d):
                mass = integral[b, d] - integral[a, d] - integral[b, c] + integral[a, c]
                return mass / np.maximum(1, (b-a)*(d-c))

            left = mean(starts, positions, starts, positions)
            right = mean(positions, ends, positions, ends)
            cross = mean(starts, positions, positions, ends)
            channels.append((left + right) / 2 - cross)
            count = bars-size+1
            best = np.zeros(bars)
            if count > 0:
                diagonal = sum(similarity[i:i+count, i:i+count] for i in range(size)) / size
                idx = np.arange(count)
                isolated = np.abs(idx[:, None]-idx[None, :]) >= size
                best[:count] = np.where(isolated, diagonal, 0).max(axis=1)
            channels.extend((best, best - best[starts]))
    return np.column_stack(channels).astype(np.float32)


class RecurrenceBoundaries(nn.Module):
    """Combine local boundaries with repeated sections on both sides."""

    def __init__(self):
        super().__init__()
        self.local = HierarchicalBoundaries()
        self.structure = nn.Sequential(
            nn.Conv1d(35, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=4, dilation=2), nn.GELU(),
            nn.Dropout(0.18), nn.Conv1d(48, 2, 1),
        )

    def forward(self, features):
        structure = self.structure(features[..., 40:].transpose(1, 2)).transpose(1, 2)
        return self.local(features[..., :48]) + structure

    def change_probability(self, features):
        return self(features)[..., 1].sigmoid()


def peaks(probabilities,threshold):
    indices=np.flatnonzero(np.asarray(probabilities)>=threshold)
    keep=[]
    for i in sorted(indices,key=lambda index:(-probabilities[index],index)):
        if i and all(abs(i-other)>=2 for other in keep):
            keep.append(int(i))
    return sorted(keep)


def boundary_candidates(probabilities, threshold):
    """Report every above-threshold bar, including adjacent candidates."""
    return (np.flatnonzero(np.asarray(probabilities)[1:] >= threshold) + 1).tolist()


def refine_sections(sections,probabilities,threshold):
    """Shift section transitions only when a nearby learned boundary is strong."""
    output=[section.copy() for section in sections]
    for i,section in enumerate(output[1:],1):
        prior=output[i-1]
        if section["mode"] not in {"chorus","final"} or prior["mode"] not in {"verse","lift"}:
            continue
        original=section["first"]
        lead_up=1 if prior["mode"]=="lift" and i>=2 else 0
        prior_start=output[i-2]["first"] if lead_up else prior["first"]
        options=range(max(prior_start+1+lead_up,original-3),min(section["last"],original+4))
        if not options:
            continue
        chosen=max(options,key=lambda bar:probabilities[bar-1]-0.035*abs(bar-original))
        if probabilities[chosen-1] < threshold:
            continue
        section["first"]=chosen
        prior["last"]=chosen-1
        if lead_up:
            prior["first"]=chosen-1
            output[i-2]["last"]=chosen-2
    return output
