"""Test style-specific rhythmic subdivisions while preserving source activity."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_cover import load_planner
from songgen.cover.band_train import partitions
from songgen.cover.character import CharacterGroove, load_character_adapter
from train_character_groove import objectives, profiles_from_targets


def new_training_windows(paths, device):
    fields = ("x", "groove", "style")
    arrays = []
    for path in sorted(paths.glob("*.npz")):
        with np.load(path) as shard:
            known = shard["style"] > 0
            if known.any():
                arrays.append([shard[field][known] for field in fields])
    return tuple(torch.as_tensor(np.concatenate(column), device=device, dtype=dtype)
                 for column, dtype in zip(zip(*arrays), (torch.float32, torch.float32, torch.long)))


@torch.no_grad()
def prepare(base, x, y, style):
    keep = style > 0
    x, y, style = x[keep], y[keep], style[keep]
    profiles = torch.as_tensor(profiles_from_targets(x.cpu().numpy(), y.cpu().numpy()), device=x.device)
    matched, swapped = [], []
    for features, tags in zip(x.split(192), style.split(192)):
        matched.append(base(features, tags)[1])
        swapped.append(base(features, 3 - tags)[1])
    return torch.cat(matched), torch.cat(swapped), profiles, style, y


def loss_per_window(logits, target):
    mask = target >= 0
    loss = F.binary_cross_entropy_with_logits(logits, target.clamp_min(0), reduction="none")
    return (loss * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)


@torch.no_grad()
def measure(model, data, thresholds):
    matched, swapped, profile, style, ref = data
    good = model(matched, profile, style)
    wrong = model(swapped, profile, 3 - style)
    report = {}
    for tag, name in ((1, "rock"), (2, "metal")):
        select = style == tag
        gold = ref[select] > 0
        known = ref[select] >= 0
        g, w = good[select], wrong[select]
        positives = (g.sigmoid() >= thresholds) & known
        loss = loss_per_window(g, ref[select])
        other_loss = loss_per_window(w, ref[select])
        report[name] = {
            "windows": int(select.sum()),
            "matched_f1": float(2 * (positives & gold).sum() / (positives.sum() + gold.sum()).clamp_min(1)),
            "matched_bce": float(loss.mean()),
            "swapped_minus_matched_bce": float((other_loss - loss).mean()),
            "correct_style_win_rate": float((loss < other_loss).float().mean()),
            "bar_density_mae": float(objectives(g, ref[select])[1]),
        }
    return report


def fit(adapter, train, validation, thresholds, epochs, contrast):
    candidate = CharacterGroove(style_residual=True).to(train[0].device)
    candidate.load_state_dict({**adapter.state_dict(), "style_steps": torch.zeros_like(candidate.style_steps)})
    candidate.requires_grad_(False)
    candidate.style_steps.requires_grad_(True)
    optimizer = torch.optim.AdamW([candidate.style_steps], lr=0.018)
    matched, swapped, profile, style, target = train
    indices = [(style == tag).nonzero().flatten() for tag in (1, 2)]
    generator = torch.Generator(device=style.device).manual_seed(42)
    before = measure(adapter, validation, thresholds)
    best_key, best_state, best_val = None, None, None
    for epoch in range(1, epochs + 1):
        choices = [pool[torch.randint(len(pool), (8192,), generator=generator, device=style.device)] for pool in indices]
        for rock, metal in zip(choices[0].split(128), choices[1].split(128)):
            ids = torch.cat((rock, metal))
            good = candidate(matched[ids], profile[ids], style[ids])
            wrong = candidate(swapped[ids], profile[ids], 3 - style[ids])
            good_loss = loss_per_window(good, target[ids])
            bad_loss = loss_per_window(wrong, target[ids])
            beat_loss = objectives(good, target[ids])[1]
            loss = good_loss.mean() + 0.75 * beat_loss
            loss += contrast * F.relu(0.035 + good_loss - bad_loss).mean()
            loss += 0.05 * candidate.style_steps.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val = measure(candidate, validation, thresholds)
        score = sum(row["matched_bce"] + 0.75 * row["bar_density_mae"]
                    - 0.15 * min(0.06, row["swapped_minus_matched_bce"]) for row in val.values())
        acceptable = all(row["matched_bce"] <= before[tag]["matched_bce"] + 0.008
                         and row["bar_density_mae"] <= before[tag]["bar_density_mae"] + 0.008
                         for tag, row in val.items())
        if acceptable and (best_key is None or score < best_key[0]):
            best_key, best_state, best_val = (score, epoch), deepcopy(candidate.state_dict()), val
        print(f"contrast {contrast:g}, epoch {epoch}, validation score {score:.4f}, eligible {acceptable}", flush=True)
    return best_key, best_state, best_val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "reference", "fixed_eval", "base", "adapter", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    baseline = load_planner(args.base).to(device)
    adapter = load_character_adapter(args.adapter).to(device)
    train, validation, holdout = partitions(args.reference, args.fixed_eval, device)
    extra = new_training_windows(args.shards, device)
    train = prepare(baseline, *(torch.cat((existing, added)) for existing, added in zip(
        (train[0], train[2], train[3]), extra)))
    validation = prepare(baseline, validation[0], validation[2], validation[3])
    holdout = prepare(baseline, holdout[0], holdout[2], holdout[3])
    thresholds = torch.as_tensor(baseline.groove_thresholds, device=device)[None, None, :, None]
    base_val = measure(adapter, validation, thresholds)
    choices = []
    for contrast in (0.0, 0.35, 0.8):
        key, state, val = fit(adapter, train, validation, thresholds, args.epochs, contrast)
        if key is not None:
            choices.append((key, contrast, state, val))
    if not choices:
        raise RuntimeError("No style adapter passed validation")
    key, contrast, weights, val = min(choices, key=lambda result: result[0])
    tuned = CharacterGroove(style_residual=True).to(device)
    tuned.load_state_dict(weights)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.cpu() for name, value in weights.items()}, args.out / "character_groove.pt")
    report = {
        "training_windows": {"rock": int((train[3] == 1).sum()), "metal": int((train[3] == 2).sum())},
        "selected": {"contrast_weight": contrast, "epoch": key[1]},
        "validation": {"v6": base_val, "style_adapter": val},
        "fixed_test": {"v6": measure(adapter, holdout, thresholds), "style_adapter": measure(tuned, holdout, thresholds)},
    }
    (args.out / "GigaMIDI_Character_Style.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
