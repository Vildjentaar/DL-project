"""Train a two-bar guitar continuation model on the artist-controlled GigaMIDI folds."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from songgen.cover.riff import PHRASE_SLOTS, PHRASE_STEPS, RiffContinuation, riff_features


def phrases(chords, melodies, groove, styles):
    width = PHRASE_SLOTS
    guitar = groove[:, :, 1, :]
    batches = []
    for start in range(width, guitar.shape[1]-width+1, width):
        current, previous = slice(start, start+width), slice(start-width, start)
        target = guitar[:, current]
        history = guitar[:, previous]
        valid = ((target >= 0).all(axis=(1, 2)) & (history >= 0).all(axis=(1, 2)) &
                 (target.sum(axis=(1, 2)) >= 3) & (history.sum(axis=(1, 2)) >= 3) & (styles > 0))
        features = riff_features(melodies[valid, current, 12:], chords[valid, current],
                                 groove[valid, current, 2].clip(0, 1), history[valid], styles[valid])
        batches.append((features, target[valid].reshape(-1, PHRASE_STEPS), styles[valid]))
    return tuple(np.concatenate(column) for column in zip(*batches))


def read_phrases(path, split=None):
    with np.load(path) as data:
        keep = (data["split"] == split) if split is not None else (data["style"] > 0)
        return phrases(data["chord"][keep], data["x"][keep], data["groove"][keep], data["style"][keep])


def batch(data, device):
    return tuple(torch.as_tensor(value, device=device, dtype=torch.float32) for value in data)


def material(data, context):
    if context:
        return data
    result = data.clone()
    result[:, 3] = 0
    return result


@torch.inference_mode()
def measure(model, data, context):
    inputs, targets, styles = data
    logits = torch.cat([model(material(chunk, context)) for chunk in inputs.split(2048)])
    output = {}
    for label, style in (("rock", 1), ("metal", 2)):
        keep = styles == style
        reference = targets[keep]
        predicted = logits[keep]
        selected = predicted.argsort(descending=True, dim=1).argsort(dim=1) < reference.sum(dim=1, keepdim=True)
        f1 = (selected * reference).sum(dim=1)/reference.sum(dim=1)
        output[label] = {"phrases": int(keep.sum()), "bce": float(binary_cross_entropy_with_logits(predicted, reference)),
                         "attack_f1_at_equal_density": float(f1.mean())}
    return output


def measure_copy(data):
    inputs, targets, styles = data
    history = inputs[:, 3]
    f1 = 2*(history*targets).sum(dim=1) / (history.sum(dim=1)+targets.sum(dim=1))
    return {label: {"phrases": int((styles == style).sum()),
                    "attack_f1": float(f1[styles == style].mean())}
            for label, style in (("rock", 1), ("metal", 2))}


def train(train_data, validation, test, device, epochs, context):
    torch.manual_seed(42)
    model = RiffContinuation().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    features, targets, styles = train_data
    pools = [(styles == style).nonzero().flatten() for style in (1, 2)]
    best = None
    for epoch in range(epochs):
        count = max(len(pool) for pool in pools)
        choices = [pool[torch.randperm(len(pool), device=device).repeat((count+len(pool)-1)//len(pool))[:count]]
                   for pool in pools]
        ids = torch.stack(choices, dim=1).flatten()
        for rows in ids.split(512):
            inputs = material(features[rows], context)
            if context:
                # A previous generated phrase is an imperfect observation at inference.
                preserve = torch.rand_like(inputs[:, 3]) >= 0.11
                inputs[:, 3] = torch.where(preserve, inputs[:, 3], 1-inputs[:, 3])
            loss = binary_cross_entropy_with_logits(model(inputs), targets[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        metrics = measure(model, validation, context)
        score = sum(item["bce"] for item in metrics.values())
        if best is None or score < best[0]:
            best = score, epoch+1, deepcopy(model.state_dict()), metrics
        print(f"context={context} epoch={epoch+1} validation_bce_sum={score:.4f}", flush=True)
    model.load_state_dict(best[2])
    return {key: value.cpu() for key, value in best[2].items()}, {
        "epoch": best[1], "validation": best[3], "test": measure(model, test, context)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controlled", "broad", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", default=8, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_rows = [read_phrases(args.controlled, 0)]
    train_rows.extend(read_phrases(path) for path in sorted(args.broad.glob("v2_train_*.npz")))
    train_arrays = tuple(np.concatenate(group) for group in zip(*train_rows))
    training = batch(train_arrays, device)
    validation = batch(read_phrases(args.controlled, 1), device)
    test = batch(read_phrases(args.controlled, 2), device)
    _, baseline = train(training, validation, test, device, args.epochs, False)
    weights, model = train(training, validation, test, device, args.epochs, True)
    report = {"device": device, "fit_phrases": {s: int((train_arrays[2] == i).sum())
                                                for s, i in (("rock", 1), ("metal", 2))},
              "without_previous_phrase": baseline, "with_previous_phrase": model,
              "copy_previous_phrase": {"validation": measure_copy(validation), "test": measure_copy(test)}}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, args.out/"riff_continuation.pt")
    (args.out/"riff_evaluation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
