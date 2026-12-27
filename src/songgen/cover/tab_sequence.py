"""Decode a guitar phrase as a path through playable string/fret positions."""

import numpy as np
import torch
from torch import nn

from .tab_performance import TECHNIQUES, TUNING, features


def phrase_inputs(notes, tuning=TUNING):
    x, _ = features(notes, tuning)
    pitches = np.asarray(notes)[:, 2]
    return x, (pitches[:, None]-np.asarray(tuning)).astype(np.float32)


def physical_scores(frets):
    playable = (frets >= 0) & (frets <= 24)
    low = -0.10*frets + 0.16*(frets == 0).float()
    span = (frets[:, 1:, None, :]-frets[:, :-1, :, None]).abs()
    jump = (torch.arange(6, device=frets.device)[:, None]-torch.arange(6, device=frets.device)).abs()
    travel = -0.11*span - 0.18*(span-4).clamp_min(0) - 0.055*jump
    return low.masked_fill(~playable, -10000), travel, playable


class TabSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(20, 48, batch_first=True, bidirectional=True)
        self.output = nn.Linear(96, 10)
        self.transitions = nn.Parameter(torch.zeros(6, 6))
        self.travel_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, frets, lengths):
        prior, travel, playable = physical_scores(frets)
        all_features = torch.cat((x, frets.clamp(-1, 26)/18), dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(all_features, lengths.cpu(),
                                                  batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=x.shape[1])
        logits = self.output(encoded)
        strings = (logits[..., :6] + 0.45*prior).masked_fill(~playable, -10000)
        edges = self.transitions + travel * self.travel_scale.clamp(0.1, 2.0)
        return strings, edges, logits[..., 6:]


def sequence_nll(nodes, edges, target, valid):
    rows = torch.arange(len(nodes), device=nodes.device)
    chosen = nodes.gather(-1, target[..., None]).squeeze(-1)
    path_score = (chosen*valid).sum(-1)
    running = nodes[:, 0]
    for i in range(1, nodes.shape[1]):
        weights = edges[:, i-1]
        path_score = path_score + weights[rows, target[:, i-1], target[:, i]]*valid[:, i]
        next_score = (running[:, :, None] + weights).logsumexp(dim=1) + nodes[:, i]
        running = torch.where(valid[:, i, None], next_score, running)
    return (running.logsumexp(-1)-path_score).sum() / valid.sum().clamp_min(1)


def decode_paths(nodes, edges, lengths):
    """Viterbi decode valid notes in a padded batch."""
    rows = torch.arange(len(nodes), device=nodes.device)
    running = nodes[:, 0]
    choices = []
    for i in range(1, nodes.shape[1]):
        score, parents = (running[:, :, None]+edges[:, i-1]).max(dim=1)
        choices.append(parents)
        running = torch.where((i < lengths)[:, None], score+nodes[:, i], running)
    positions = torch.empty(nodes.shape[:2], device=nodes.device, dtype=torch.long)
    state = running.argmax(-1)
    for i in range(nodes.shape[1]-1, -1, -1):
        positions[:, i] = state
        if i:
            state = torch.where(i < lengths, choices[i-1][rows, state], state)
    return positions


def load_sequence(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TabSequence()
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["alpha"], checkpoint["thresholds"], checkpoint["active_techniques"]


@torch.inference_mode()
def annotate_sequence(model, phrase):
    net, alpha, thresholds, active = model
    notes = [row[:3] for row in phrase]
    x, frets = phrase_inputs(notes)
    if not ((frets >= 0) & (frets <= 24)).any(axis=1).all():
        return []
    x, frets = torch.from_numpy(x[None]), torch.from_numpy(frets[None])
    lengths = torch.tensor([len(notes)])
    nodes, edges, techniques = net(x, frets, lengths)
    prior, physical, _ = physical_scores(frets)
    strings = decode_paths(nodes+alpha*prior, edges+alpha*physical, lengths)[0]
    labels = techniques[0].sigmoid() >= torch.tensor(thresholds)
    return [(int(string)+1, int(frets[0, i, string]), tuple(
        tag for j, tag in enumerate(TECHNIQUES) if active[j] and bool(labels[i, j])))
        for i, string in enumerate(strings)]
