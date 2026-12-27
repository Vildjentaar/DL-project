"""Predict guitar, bass and kick density from melody and source harmony."""

import numpy as np
import torch
from torch import nn


def arrangement_features(melody, chords, styles):
    histogram = melody[..., :12]
    onsets = melody[..., 12:]
    x = np.zeros((*chords.shape, 19), dtype=np.float32)
    x[..., :8] = onsets
    x[..., 8] = histogram.sum(-1) > 0
    x[..., 9] = histogram.max(-1)
    x[..., 10] = (histogram > 0.15).sum(-1)/5
    known = chords >= 0
    for quality in range(3):
        x[..., 11+quality] = (chords%3 == quality) & known
    change = np.diff(chords//3, axis=-1, prepend=chords[..., :1]//3)
    x[..., 14] = (change != 0) & known
    x[..., 15] = (change%12 == 5) | (change%12 == 7)
    x[..., 16] = np.arange(chords.shape[-1])%2
    x[..., 17] = np.asarray(styles)[...,None] == 2
    x[..., 18] = known
    return x


class ArrangementDensity(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(19,80,3,padding=1),nn.GELU(),
                                    nn.Conv1d(80,80,5,padding=2),nn.GELU(),
                                    nn.Conv1d(80,3,1))

    def forward(self,x):
        return self.layers(x.transpose(1,2)).transpose(1,2)


def load_density(path):
    model = ArrangementDensity()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_song(model, melody, harmony):
    from .band_plan import pitch_histogram

    features=np.zeros((len(harmony),20),dtype=np.float32)
    for slot in range(len(harmony)):
        hist=pitch_histogram(melody,slot*8,(slot+1)*8)
        features[slot,:12]=hist/max(1,hist.sum())
    for start,_,_ in melody:
        if 0 <= start < len(harmony)*8:
            features[start//8,12+start%8] = 1
    chords=np.array([chord["root"]*3+(1 if 3 in chord["intervals"] else
                                        0 if 4 in chord["intervals"] else 2) for chord in harmony])
    inputs=arrangement_features(features,chords,2)
    result=model(torch.from_numpy(inputs[None]))[0].sigmoid().numpy()
    return result.reshape(-1,2,3).sum(1)*8
