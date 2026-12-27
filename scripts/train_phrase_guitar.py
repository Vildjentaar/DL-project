"""Learn the rhythm, sustain and chord voicing of four-bar SynthTab phrases."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from songgen.cover.phrase_guitar import HALF, STEPS, PhraseGuitar, context
from train_tab_performance import song_fold, tab_tracks


def data(path, device):
    groups = [[], [], []]
    titles = [set(), set(), set()]
    for title, attacks, _ in tab_tracks(path):
        fold = song_fold(title)
        end = int(max(attacks, default=0))
        if end < STEPS:
            continue
        grid = np.zeros((end+1, 3), dtype=np.float32)
        for onset, chord in attacks.items():
            step = round(onset)
            if step > end or abs(step-onset) > 0.30:
                continue
            # Guitar scores carry explicit note lengths and multi-string attacks.
            grid[step] = (1, min(1, max(note[1]-note[0] for note in chord)/9), len(chord) > 1)
        for start in range(0, end-STEPS+1, STEPS):
            phrase = grid[start:start+STEPS]
            seed, target = phrase[:HALF], phrase[HALF:]
            if min(seed[:, 0].sum(), target[:, 0].sum()) < 4:
                continue
            groups[fold].append((context(seed, float(seed[:, 0].mean())), target.copy()))
            titles[fold].add(title)
    return [(torch.tensor(np.stack(x), device=device), torch.tensor(np.stack(y), device=device))
            for x, y in (zip(*group) for group in groups)], [len(s) for s in titles]


@torch.no_grad()
def evaluate(model, data, prior=None):
    x, y = data
    p = model(x).sigmoid()
    attacks = y[..., 0]
    copied = x[:, :HALF, 0]
    pred = copied.bool() if prior is None else (
        (p[..., 0]+prior*copied).argsort(dim=1, descending=True).argsort(dim=1) <
        copied.sum(1, keepdim=True))
    mask = attacks.bool()
    return {"phrases": len(y), "attack_f1": float((2*(pred*attacks).sum(1)/(pred.sum(1)+attacks.sum(1))).mean()),
            "copy_first_half_f1": float((2*(copied*attacks).sum(1)/(copied.sum(1)+attacks.sum(1))).mean()),
            "duration_mae_steps": float((p[..., 1][mask]-y[..., 1][mask]).abs().mean()*9),
            "constant_duration_mae_steps": float((0.5-y[..., 1][mask]).abs().mean()*9),
            "chord_bce": float(F.binary_cross_entropy(p[..., 2][mask], y[..., 2][mask])),
            "attack_bce": float(F.binary_cross_entropy(p[..., 0], attacks))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (train, val, test), songs = data(args.archive, device)
    model = PhraseGuitar().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = None
    for epoch in range(1, 19):
        for indices in torch.randperm(len(train[0]), device=device).split(96):
            x, y = (tensor[indices] for tensor in train)
            prediction = model(x)
            mask = y[..., 0].bool()
            loss = F.binary_cross_entropy_with_logits(prediction[..., 0], y[..., 0])
            loss += 0.70*F.smooth_l1_loss(prediction[..., 1][mask].sigmoid(), y[..., 1][mask])
            loss += 0.35*F.binary_cross_entropy_with_logits(prediction[..., 2][mask], y[..., 2][mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        metrics = evaluate(model, val)
        score = metrics["attack_bce"] + 0.10*metrics["duration_mae_steps"] + 0.25*metrics["chord_bce"]
        if best is None or score < best[0]:
            best = score, deepcopy(model.state_dict()), epoch
        print(f"epoch={epoch} validation={score:.4f}", flush=True)
    model.load_state_dict(best[1])
    prior = max((None, 0.0, 0.25, 0.5, 0.75),
                key=lambda weight: evaluate(model, val, weight)["attack_f1"])
    report = {"training_phrases": len(train[0]), "songs_by_split": songs, "epoch": best[2],
              "attack_prior": prior, "validation": evaluate(model, val, prior),
              "test": evaluate(model, test, prior), "test_without_copy": evaluate(model, test, 0.0)}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": {k: v.cpu() for k, v in best[1].items()}, "attack_prior": prior},
               args.out/"phrase_guitar.pt")
    (args.out/"phrase_guitar_evaluation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
