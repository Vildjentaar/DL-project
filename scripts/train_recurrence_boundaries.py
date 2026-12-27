"""Fine-tune motif-change detection for high recall on labeled songs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from songgen.cover.section_boundaries import (
    HierarchicalBoundaries,
    RecurrenceBoundaries,
    boundary_candidates,
    recurrence_features,
)
from train_hierarchical_boundaries import evaluate, predict_probabilities
from train_section_boundaries import batches, load, score


def add_context(rows):
    return [(np.column_stack((x, recurrence_features(x))), y, a, b) for x, y, a, b in rows]


def choose_threshold(probabilities, validation, required_recall):
    options = []
    for threshold in np.arange(0.05, 0.86, 0.01):
        guesses = [boundary_candidates(p, threshold) for p in probabilities]
        result = score(guesses, validation, 0)
        options.append((result["recall"] >= required_recall, result["f1"], float(threshold), result))
    return max(options, key=lambda option: option[:3])


def train_member(train, validation, initial, epochs, seed, device):
    torch.manual_seed(seed)
    model = RecurrenceBoundaries().to(device)
    model.local.load_state_dict(initial)
    # A new context branch starts as a small correction to the saved model.
    torch.nn.init.zeros_(model.structure[-1].weight)
    torch.nn.init.zeros_(model.structure[-1].bias)
    optimizer = torch.optim.AdamW([
        {"params": model.local.parameters(), "lr": 0.00045},
        {"params": model.structure.parameters(), "lr": 0.00125},
    ])
    weights = torch.tensor([2.0, 3.5], device=device)
    best = None
    for epoch in range(1, epochs+1):
        model.train()
        for x, y in batches(train, device, shuffle=True):
            shift = int(torch.randint(0, 12, ()).item())
            x[..., :12] = x[..., :12].roll(shift, dims=-1)
            x[..., 28:40] = x[..., 28:40].roll(shift, dims=-1)
            valid = y[..., 0] >= 0
            loss = binary_cross_entropy_with_logits(model(x)[valid], y[valid], pos_weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 4 == 0 or epoch == epochs:
            model.eval()
            _, f1, _, metrics = choose_threshold(predict_probabilities(model, validation, device), validation, 0.81)
            if best is None or f1 > best[0]:
                best = (f1, epoch, deepcopy(model.state_dict()))
            if epoch % 20 == 0 or epoch == epochs:
                print(f"seed={seed} epoch={epoch} validation={metrics}", flush=True)
    model.load_state_dict(best[2])
    return model.eval(), best[1]


def ensemble(models, rows, device):
    predictions = [predict_probabilities(model, rows, device) for model in models]
    return [np.mean(group, axis=0) for group in zip(*predictions)]


def evaluate_candidates(probabilities, rows, threshold):
    predictions = [boundary_candidates(p, threshold) for p in probabilities]
    return {
        "threshold": threshold,
        "exact": score(predictions, rows, 0),
        "within_one_bar": score(predictions, rows, 1),
        "predicted": sum(map(len, predictions)),
        "bars": sum(len(x)-1 for x, *_ in rows),
        "human_labels": sum(len(a)+len(b) for _, _, a, b in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "previous_model", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits = load(args.archive, motif_changes=True)
    train, validation, test = map(add_context, splits)
    previous = torch.load(args.previous_model, map_location="cpu", weights_only=True)
    initial = previous["hierarchical_weights"]
    legacy = HierarchicalBoundaries().to(args.device)
    legacy.load_state_dict(initial)
    legacy.eval()
    models, epochs = zip(*(train_member(train, validation, initial, args.epochs, seed, args.device)
                          for seed in (42, 71, 103)))
    validation_probabilities = ensemble(models, validation, args.device)
    _, _, threshold, validation_metrics = choose_threshold(validation_probabilities, validation, 0.81)
    _, _, planning_threshold, _ = choose_threshold(validation_probabilities, validation, 0.0)
    old_validation = predict_probabilities(legacy, splits[1], args.device)
    old_test = predict_probabilities(legacy, splits[2], args.device)
    _, _, old_cut, _ = choose_threshold(old_validation, splits[1], 0.81)
    report = {
        "songs_by_split": list(map(len, splits)),
        "selected_epochs": epochs,
        "required_test_recall": 0.75,
        "validation": validation_metrics,
        "test": {
            "recurrence": evaluate_candidates(ensemble(models, test, args.device), test, threshold),
            "previous_same_calibration": evaluate_candidates(old_test, splits[2], old_cut),
            "previous_default": evaluate(old_test, splits[2], previous["threshold"]),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "recurrence_weights": [{k: v.cpu() for k, v in model.state_dict().items()} for model in models],
        "threshold": threshold,
        "planning_threshold": planning_threshold,
    }, args.output/"recurrence_boundaries.pt")
    serialized = json.dumps(report, indent=2) + "\n"
    (args.output/"recurrence_boundaries_evaluation.json").write_text(serialized)
    print(serialized)


if __name__ == "__main__":
    main()
