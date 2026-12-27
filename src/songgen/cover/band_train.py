"""Train a joint chord and multi-instrument groove planner."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import FEATURES, SLOTS, STEPS, STYLES, TEMPLATE


class BandPlanner(nn.Module):
    def __init__(self, width=128, conditioned=False):
        super().__init__()
        self.inputs = nn.Linear(FEATURES, width)
        self.positions = nn.Parameter(torch.zeros(1, SLOTS, width))
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 3, dropout=0.1,
                                       activation="gelu", batch_first=True, norm_first=True),
            num_layers=3, enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(width)
        self.chords = nn.Linear(width, 36)
        self.groove = nn.Linear(width, 5 * STEPS)
        self.conditioned = conditioned
        if conditioned:
            self.style_embedding = nn.Embedding(len(STYLES), width, padding_idx=0)
            self.rhythm_context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
            self.relative_chords = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 3))
            roots = torch.arange(12)
            self.register_buffer("relative_pitch", (roots[:, None] + roots[None, :]) % 12)

    def forward(self, x, style=None):
        hidden = self.norm(self.blocks(self.inputs(x) + self.positions))
        chords = self.chords(hidden)
        if self.conditioned:
            if style is None:
                style = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            pitch = x[..., :12][..., self.relative_pitch]
            phrase = pitch.mean(1, keepdim=True).expand_as(pitch)
            chords = chords + self.relative_chords(torch.cat((pitch, phrase), dim=-1)).flatten(-2)
            hidden = hidden + self.rhythm_context(hidden + self.style_embedding(style)[:, None])
        return chords, self.groove(hidden).unflatten(-1, (5, STEPS))


def transpose_pitch(inputs, semitones):
    return torch.cat([inputs[..., :12].roll(semitones, -1), inputs[..., 12:]], dim=-1)


def metrics(model, x, chord, groove, style, batch_size, *, thresholds=None, by_role=False):
    model.eval()
    with torch.inference_mode():
        batches = [model(chunk, tags) for chunk, tags in zip(x.split(batch_size), style.split(batch_size))]
        predicted = torch.cat([a for a, _ in batches])
        beats = torch.cat([b for _, b in batches])
        mask = chord >= 0
        guess = predicted.argmax(-1)
        observed = groove >= 0
        gold = groove > 0
        positives = (beats >= 0) & observed
        tp = (positives & gold).sum().item()
        f1 = (2 * tp) / max(1, positives.sum().item() + gold.sum().item())
        report = {
            "chord_nll": F.cross_entropy(predicted[mask], chord[mask]).item(),
            "root_accuracy": ((guess[mask] // 3) == (chord[mask] // 3)).float().mean().item(),
            "proxy_chord_accuracy": (guess[mask] == chord[mask]).float().mean().item(),
            "groove_micro_f1": f1, "proxy_chord_slots": int(mask.sum()),
            "groove_bce": F.binary_cross_entropy_with_logits(beats[observed], groove[observed]).item(),
        }
        if thresholds is not None:
            positives = (beats.sigmoid() >= beats.new_tensor(thresholds)[None, None, :, None]) & observed
            matches = (positives & gold).sum().item()
            report["groove_calibrated_f1"] = 2 * matches / max(1, positives.sum().item() + gold.sum().item())
        if by_role:
            roles = ("bass", "guitar", "kick", "snare", "hi_hat")
            report["groove_by_role"] = {}
            for index, role in enumerate(roles):
                valid = observed[:, :, index]
                if valid.any():
                    predicted_role = positives[:, :, index]
                    gold_role = gold[:, :, index]
                    report["groove_by_role"][role] = {
                        "bce": F.binary_cross_entropy_with_logits(beats[:, :, index][valid], groove[:, :, index][valid]).item(),
                        "f1": 2 * (predicted_role & gold_role).sum().item()
                              / max(1, predicted_role.sum().item() + gold_role.sum().item()),
                    }
        return report


@torch.inference_mode()
def calibrate_groove(model, x, groove, style, batch_size):
    model.eval()
    beats = torch.cat([model(chunk, tags)[1].sigmoid()
                       for chunk, tags in zip(x.split(batch_size), style.split(batch_size))])
    thresholds = []
    targets = groove > 0
    for role in range(groove.shape[2]):
        gold = targets[:, :, role]
        best = (-1.0, 0.5)
        for point in range(20, 61):
            threshold = point / 100
            hits = (beats[:, :, role] >= threshold) & (groove[:, :, role] >= 0)
            f1 = 2 * (hits & gold).sum().item() / max(1, hits.sum().item() + gold.sum().item())
            best = max(best, (f1, threshold))
        thresholds.append(best[1])
    return thresholds


def partitions(data, fixed_eval, device):
    with np.load(data) as dataset:
        split = dataset["split"]
        style = dataset["style"] if "style" in dataset else np.zeros_like(split)
        values = {name: dataset[name] for name in ("x", "chord", "groove")}
    indices = [np.flatnonzero(split == p) for p in range(3)]
    if fixed_eval:
        def key(record):
            return record["md5"], record["start_step"], record["artist_group"]

        expanded = json.loads(data.with_name("windows.json").read_text(encoding="utf-8"))
        fixed = json.loads(fixed_eval.with_name("windows.json").read_text(encoding="utf-8"))
        if len(expanded) != len(split):
            raise ValueError("Expanded corpus manifest and tensors do not match")
        lookup = {key(record): i for i, record in enumerate(expanded)}
        if len(lookup) != len(expanded):
            raise ValueError("Expanded corpus contains duplicate window identifiers")
        with np.load(fixed_eval) as original:
            if len(fixed) != len(original["split"]):
                raise ValueError("Fixed evaluation manifest and tensors do not match")
            for part in (1, 2):
                old = np.flatnonzero(original["split"] == part)
                current = np.array([lookup[key(fixed[i])] for i in old])
                if not np.all(split[current] == part):
                    raise ValueError("Fixed evaluation windows crossed a split")
                for name, value in values.items():
                    if not np.array_equal(value[current], original[name][old]):
                        raise ValueError(f"Fixed evaluation values changed: {name}")
                indices[part] = current
    return [tuple(torch.as_tensor(values[name][ix], device=device) for name in values)
            + (torch.as_tensor(style[ix], device=device),) for ix in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fixed-eval", type=Path, help="Pin validation and test to this corpus")
    parser.add_argument("--condition-style", action="store_true")
    parser.add_argument("--labeled-only", action="store_true", help="Use known rock or metal labels for training")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Epochs and batch size must be positive")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "band_planner.pt"
    if checkpoint.is_dir():
        parser.error(f"Checkpoint path is a directory: {checkpoint}")
    train, val, test = partitions(args.data, args.fixed_eval, args.device)
    if args.labeled_only:
        mask = train[3] != STYLES["unknown"]
        train = tuple(values[mask] for values in train)
        if not len(train[0]):
            parser.error("--labeled-only removed every training example")
    model = BandPlanner(conditioned=args.condition_style).to(args.device)
    style_counts = torch.bincount(train[3], minlength=len(STYLES))
    style_weights = torch.clamp((style_counts[STYLES["rock"]] / style_counts.clamp_min(1)).sqrt(), 1.0, 4.0)
    style_weights[STYLES["unknown"]] = 1.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    best_loss = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids in torch.randperm(len(train[0]), device=args.device).split(args.batch):
            lead, labels, beats, style = (items[ids] for items in train)
            shift = int(rng.integers(0, 12))
            lead = transpose_pitch(lead, shift)
            labels = torch.where(labels >= 0, ((labels // 3 + shift) % 12) * 3 + labels % 3, labels)
            optimizer.zero_grad(set_to_none=True)
            roots, patterns = model(lead, style)
            loss = F.cross_entropy(roots.flatten(0, 1), labels.flatten(), ignore_index=-100)
            if args.condition_style:
                root_labels = torch.where(labels >= 0, labels // 3, labels)
                root_scores = roots.unflatten(-1, (12, 3)).logsumexp(-1)
                loss += 0.35 * F.cross_entropy(root_scores.flatten(0, 1), root_labels.flatten(), ignore_index=-100)
                weights = style_weights[style]
            else:
                weights = torch.ones_like(style, dtype=patterns.dtype)
            observed = beats >= 0
            groove_losses = F.binary_cross_entropy_with_logits(patterns, beats.clamp_min(0), reduction="none")
            per_example = (groove_losses * observed).sum((1, 2, 3)) / observed.sum((1, 2, 3)).clamp_min(1)
            loss += 0.85 * (per_example * weights).sum() / weights.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        result = metrics(model, *val, args.batch)
        history.append({"epoch": epoch, **result})
        print(f"Epoch {epoch}/{args.epochs} validation NLL {result['chord_nll']:.3f}, root accuracy {result['root_accuracy']:.3f}", flush=True)
        if result["chord_nll"] < best_loss:
            best_loss, best_epoch = result["chord_nll"], epoch
            with checkpoint.open("wb") as handle:
                torch.save({"state_dict": model.state_dict(), "width": 128,
                            "conditioned": args.condition_style}, handle)
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    thresholds = None
    if args.condition_style:
        thresholds = calibrate_groove(model, val[0], val[2], val[3], args.batch)
        state["groove_thresholds"] = thresholds
        with checkpoint.open("wb") as handle:
            torch.save(state, handle)
    shifted = transpose_pitch(test[0], 5)
    pitch_evidence = torch.as_tensor(TEMPLATE, device=args.device)
    mask = test[1] >= 0
    # Compare with a deterministic local melody histogram chord heuristic.
    heuristic_scores = test[0][..., :12] @ pitch_evidence.T
    heuristic_scores -= torch.as_tensor(TEMPLATE.sum(1), device=args.device) * 0.01
    guessed_roots = heuristic_scores.argmax(-1) // 3
    root_prior = (train[1][train[1] >= 0] // 3).bincount(minlength=12).argmax()
    report = {"dataset_windows": [len(train[0]), len(val[0]), len(test[0])],
              "conditioned": args.condition_style, "fixed_evaluation": bool(args.fixed_eval),
              "labeled_only": args.labeled_only,
              "train_windows_without_drum_targets": int((train[2][:, 0, 2, 0] < 0).sum()),
              "parameters": sum(p.numel() for p in model.parameters()), "seed": args.seed, "device": args.device,
              "best_epoch": best_epoch, "validation": history,
              "test_aligned": metrics(model, *test, args.batch, thresholds=thresholds),
              "test_pitch_shifted": metrics(model, shifted, *test[1:], args.batch),
              "test_no_melody": metrics(model, torch.zeros_like(test[0]), *test[1:], args.batch),
              "test_heuristic_root_accuracy": ((guessed_roots[mask]) == (test[1][mask] // 3)).float().mean().item(),
              "test_train_prior_root_accuracy": (root_prior == test[1][mask] // 3).float().mean().item(),
              "note": "Chord targets are inferred from original bass and guitar; this is not blind listening or manual chord ground truth."}
    if args.condition_style:
        report["groove_thresholds"] = thresholds
        report["train_windows_by_style"] = dict(zip(STYLES, style_counts.tolist()))
        report["groove_loss_weights_by_style"] = dict(zip(STYLES, style_weights.tolist()))
        report["style_tests"] = {}
        for name in ("rock", "metal"):
            style_id = STYLES[name]
            subset = tuple(values[test[3] == style_id] for values in test)
            if len(subset[0]):
                swapped = torch.full_like(subset[3], STYLES["metal" if name == "rock" else "rock"])
                report["style_tests"][name] = {
                    "windows": len(subset[0]),
                    "matched": metrics(model, *subset, args.batch, thresholds=thresholds, by_role=True),
                    "swapped": metrics(model, *subset[:3], swapped, args.batch, thresholds=thresholds, by_role=True),
                    "unknown": metrics(model, *subset[:3], torch.zeros_like(swapped), args.batch, thresholds=thresholds),
                }
    (args.out / "band_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k.startswith("test_")}), flush=True)


if __name__ == "__main__":
    main()
