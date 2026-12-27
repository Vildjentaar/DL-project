"""Validation-only V2b groove fine-tuning with a matched BCE control."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from songgen.cover.band_cover import load_planner
from songgen.cover.band_plan import STYLES
from songgen.cover.band_train import partitions


ROLE_PAIRS = {"guitar_bass": (1, 0), "bass_kick": (0, 2)}
TRAINABLE = ("groove_head1.", "groove_head2.", "slot_groove_head.", "cross_role_")


def masked_mean(values, observed):
    return (values * observed).sum() / observed.sum().clamp_min(1)


def groove_loss(logits, target, joint_weight, joint_objective):
    observed = target >= 0
    gold = target.clamp_min(0)
    individual = masked_mean(F.binary_cross_entropy_with_logits(logits, gold, reduction="none"), observed)
    if joint_weight == 0:
        return individual
    # Penalize false as well as missed simultaneous attacks. A synchronization
    # reward alone would favor unnecessary attacks in every role.
    probs = logits.sigmoid()
    joint = []
    for left, right in ROLE_PAIRS.values():
        predicted = (probs[:, :, left] * probs[:, :, right]).clamp(1e-6, 1 - 1e-6)
        label = gold[:, :, left] * gold[:, :, right]
        jointly_observed = observed[:, :, left] & observed[:, :, right]
        if joint_objective == "soft_f1":
            matched = (predicted * label * jointly_observed).sum()
            total = ((predicted + label) * jointly_observed).sum()
            joint.append(1 - 2 * matched / total.clamp_min(1))
        else:
            joint.append(masked_mean(F.binary_cross_entropy(predicted, label, reduction="none"), jointly_observed))
    return individual + joint_weight * torch.stack(joint).mean()


@torch.inference_mode()
def evaluate(model, data, thresholds, batch_size):
    x, chords, target, style = data
    results = [model(inputs, tags) for inputs, tags in zip(x.split(batch_size), style.split(batch_size))]
    harmonic = torch.cat([row[0] for row in results])
    logits = torch.cat([row[1] for row in results])
    observed = target >= 0
    predicted = logits.sigmoid() >= thresholds
    gold = target > 0

    def summarize(predicted_mask, gold_mask, valid):
        p = int((predicted_mask & valid).sum())
        g = int((gold_mask & valid).sum())
        tp = int((predicted_mask & gold_mask & valid).sum())
        return {"f1": 2 * tp / max(1, p + g), "predicted": p, "reference": g, "matched": tp}

    metrics = {"individual": summarize(predicted, gold, observed), "roles": {}, "pairs": {}}
    for index, name in enumerate(("bass", "guitar", "kick", "snare", "hi_hat")):
        metrics["roles"][name] = summarize(predicted[:, :, index], gold[:, :, index], observed[:, :, index])
    for name, (left, right) in ROLE_PAIRS.items():
        metrics["pairs"][name] = summarize(predicted[:, :, left] & predicted[:, :, right],
                                            gold[:, :, left] & gold[:, :, right],
                                            observed[:, :, left] & observed[:, :, right])
    metrics["root_accuracy"] = float((harmonic.argmax(-1)[chords >= 0] // 3 == chords[chords >= 0] // 3).float().mean())
    return metrics, harmonic


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("base_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--joint-objective", choices=("bce", "soft_f1"), default="bce")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this fine-tuning experiment")
    device = torch.device("cuda")
    train, val, _ = partitions(args.dataset, None, device)
    train = tuple(values[train[3] != STYLES["unknown"]] for values in train)
    reference = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
    if reference.get("arch") != "band_planner_v2" or not reference.get("use_slot_attn"):
        raise ValueError("Expected a trained BandPlannerV2b checkpoint")
    thresholds = torch.tensor(reference["groove_thresholds"], device=device).view(1, 1, -1, 1)
    batch_size = 64
    locked = load_planner(args.base_checkpoint).to(device).eval()
    base_metrics, base_harmony = evaluate(locked, val, thresholds, batch_size)
    del locked
    report = {"device": torch.cuda.get_device_name(), "seed": args.seed, "epochs": args.epochs,
              "learning_rate": 2e-4, "batch_size": batch_size, "joint_objective": args.joint_objective,
              "base_checkpoint_sha256": sha256(args.base_checkpoint),
              "train_windows": len(train[0]), "validation_windows": len(val[0]),
              "scope": "Existing development split; no test split evaluated",
              "base": base_metrics, "runs": {}}

    def save_report():
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def objective(result):
        individual = result["individual"]["f1"]
        pairs = [value["f1"] for value in result["pairs"].values()]
        return individual + 0.5 * sum(pairs)

    print(json.dumps({"baseline": base_metrics}), flush=True)
    for name, weight in (("bce_control", 0.0), ("joint_candidate", 0.35)):
        torch.cuda.reset_peak_memory_stats()
        model = load_planner(args.base_checkpoint).to(device).eval()
        # Keep deterministic frozen representations and exactly preserve chords.
        for param_name, param in model.named_parameters():
            param.requires_grad_(param_name.startswith(TRAINABLE))
        weights = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(weights, lr=report["learning_rate"])
        generator = torch.Generator(device=device).manual_seed(args.seed)
        started = time.perf_counter()
        run = {"joint_loss_weight": weight, "history": [], "best_epoch": 0, "best": base_metrics}
        report["runs"][name] = run
        for epoch in range(1, args.epochs + 1):
            for indices in torch.randperm(len(train[0]), device=device, generator=generator).split(batch_size):
                x, _, target, tags = (column[indices] for column in train)
                optimizer.zero_grad(set_to_none=True)
                _, logits = model(x, tags)
                loss = groove_loss(logits, target, weight, args.joint_objective)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(weights, 1)
                optimizer.step()
            result, harmony = evaluate(model, val, thresholds, batch_size)
            max_shift = float((harmony - base_harmony).abs().max())
            if max_shift != 0:
                raise AssertionError(f"Fine-tuning altered frozen harmony logits by {max_shift:g}")
            run["history"].append({"epoch": epoch, "harmony_max_logit_shift": max_shift, **result})
            # Joint improvement may not sacrifice overall note-attack F1.
            if (result["individual"]["f1"] >= base_metrics["individual"]["f1"] - 0.001
                    and objective(result) > objective(run["best"])):
                run["best_epoch"] = epoch
                run["best"] = result
                path = args.output / f"{name}.pt"
                state = dict(reference)
                state["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
                state["joint_groove_finetune"] = {"seed": args.seed, "epoch": epoch, "joint_loss_weight": weight,
                                                 "joint_objective": args.joint_objective}
                staging = path.with_suffix(".tmp")
                torch.save(state, staging)
                staging.replace(path)
                run["checkpoint_sha256"] = sha256(path)
            run["seconds"] = round(time.perf_counter() - started, 2)
            run["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            save_report()
            print(name, epoch, round(result["individual"]["f1"], 5),
                  {k: round(v["f1"], 5) for k, v in result["pairs"].items()}, flush=True)


if __name__ == "__main__":
    main()
