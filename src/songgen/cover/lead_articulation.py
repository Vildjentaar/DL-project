"""Guitar articulation conditioned on local note timing and interval."""

import numpy as np
import torch
from torch import nn

GATE_LEVELS = (0.30, 0.48, 0.62, 0.75, 0.86, 0.94, 1.0)


def gate_features(gap, prior_gap, interval, next_interval, phase, pitch):
    return (np.log1p(min(gap, 32))/3.5, np.log1p(min(prior_gap, 32))/3.5,
            np.clip(interval,-12,12)/12, np.clip(next_interval,-12,12)/12,
            np.sin(phase*np.pi/8), np.cos(phase*np.pi/8), np.clip((pitch-60)/20,-1,1))


class LeadArticulation(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(7, 48), nn.LayerNorm(48), nn.GELU(),
                         nn.Linear(48, 32), nn.GELU(), nn.Linear(32, len(GATE_LEVELS)))


def gate_median(logits):
    levels = logits.new_tensor(GATE_LEVELS[:logits.shape[-1]])
    index = (logits.softmax(-1).cumsum(-1) < 0.50).sum(-1)
    return levels[index]


def gated_duration(logits, threshold):
    """Treat shortened articulations as distinct from fully held notes."""
    split = 5  # classes below 90% of the inter-onset interval
    probability = logits.softmax(-1)[..., :split].sum(-1)
    short = gate_median(logits[..., :split])
    return torch.where(probability >= threshold, short, torch.ones_like(short))
