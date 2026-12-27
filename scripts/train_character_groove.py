"""Train the source-energy adapter on coarse activity from arrangement MIDI."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_cover import load_planner
from songgen.cover.character import CharacterGroove, activity_profile


def profiles_from_targets(x, y):
    active = (y > 0).any(axis=(1, 3))[:, None, :, None]
    density = (y > 0).sum(axis=(2, 3)) / np.maximum(1, (active & (y >= 0)).sum(axis=(2, 3)))
    lead = x[..., 12:].mean(axis=-1)
    return np.stack([activity_profile(level) for level in 0.82 * density + 0.18 * lead])


def materialize(paths, model, device, rng):
    chunks = []
    for path in paths:
        with np.load(path) as shard:
            take = rng.choice(len(shard["x"]), min(900, len(shard["x"])), replace=False)
            x, y, styles = (shard[key][take] for key in ("x", "groove", "style"))
        # Expose only aggregate activity. Exact attack times remain prediction targets.
        profiles = profiles_from_targets(x, y)
        features = torch.as_tensor(x, device=device, dtype=torch.float32)
        tags = torch.as_tensor(styles, device=device, dtype=torch.long)
        with torch.no_grad():
            logits = torch.cat([model(a, b)[1] for a, b in zip(features.split(192), tags.split(192))])
        chunks.append((logits, torch.as_tensor(profiles, device=device),
                       tags, torch.as_tensor(y, device=device, dtype=torch.float32)))
    return tuple(torch.cat(values) for values in zip(*chunks))


def objectives(logits, target):
    mask = target >= 0
    gold = target.clamp_min(0)
    bce = F.binary_cross_entropy_with_logits(logits[mask], gold[mask])
    count = mask.sum(dim=(2, 3)).clamp_min(1)
    predicted = (logits.sigmoid() * mask).sum(dim=(2, 3)) / count
    observed = gold.sum(dim=(2, 3)) / count
    shape = F.l1_loss(predicted.unflatten(1, (-1, 2)).mean(-1),
                      observed.unflatten(1, (-1, 2)).mean(-1))
    return bce, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.shard_count < 2 or args.epochs < 1:
        parser.error("Select at least two shards and one epoch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    paths = sorted(args.shards.glob("*.npz"))
    selected = rng.permutation(paths)[:args.shard_count]
    if len(selected) < 2:
        parser.error("Not enough prepared arrangement shards")
    val_count = max(1, len(selected) // 8)
    baseline = load_planner(args.checkpoint).to(device)
    train = materialize(selected[val_count:], baseline, device, rng)
    val = materialize(selected[:val_count], baseline, device, rng)
    adapter = CharacterGroove().to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.005)
    logits, profile, style, labels = val
    old_bce, old_shape = objectives(logits, labels)
    best = float("inf")
    history = []
    print(f"{len(train[0]):,} train, {len(val[0]):,} validation on {device}", flush=True)
    for epoch in range(args.epochs):
        for ids in torch.randperm(len(train[0]), device=device).split(256):
            logit, condition, tags, gold = (v[ids] for v in train)
            # Augment the coarse activity to tolerate instrumentation changes on a real input.
            condition = condition + 0.06 * torch.randn_like(condition)
            pred = adapter(logit, condition, tags)
            bce, shape = objectives(pred, gold)
            opt.zero_grad(set_to_none=True)
            (bce + 0.7 * shape).backward()
            opt.step()
        with torch.no_grad():
            bce, shape = objectives(adapter(logits, profile, style), labels)
        row = {"epoch": epoch + 1, "rhythm_bce": bce.item(), "bar_density_mae": shape.item()}
        history.append(row)
        print(row, flush=True)
        score = bce.item() + 0.7 * shape.item()
        if score < best:
            best = score
            chosen = row
            weights = deepcopy(adapter.state_dict())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in weights.items()}, args.out / "character_groove.pt")
    report = {"device": str(device), "train_windows": len(train[0]), "validation_windows": len(val[0]),
              "validation_design": "Separate broad-corpus shards evaluated against V4 on the same examples",
              "baseline": {"rhythm_bce": old_bce.item(), "bar_density_mae": old_shape.item()},
              "selected": chosen, "history": history}
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
