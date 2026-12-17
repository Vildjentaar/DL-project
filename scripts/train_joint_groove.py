"""Learn joint sixteenth-note attack states and audit instrument coordination."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from songgen.cover.band_cover import load_planner
from songgen.cover.band_train import partitions
from songgen.cover.character import JointGroove, decode_joint_attacks, load_character_adapter
from train_character_style import new_training_windows, prepare


def compatible_states(target, patterns):
    observed = target.transpose(-1, -2).unsqueeze(-2)
    return ((observed == patterns) | (observed < 0)).all(dim=-1)


def event_nll(distribution, compatible):
    return -distribution.log_softmax(dim=-1).masked_fill(~compatible, -torch.inf).logsumexp(-1).mean()


def density_error(logits, gold):
    mask = gold >= 0
    target = gold.clamp_min(0)
    predicted = logits.sigmoid()
    total = mask.sum(dim=(2, 3)).clamp_min(1)
    return (((predicted * mask).sum(dim=(2, 3)) - target.sum(dim=(2, 3))) / total
            ).unflatten(1, (-1, 2)).mean(-1).abs().mean()


@torch.inference_mode()
def evaluate(model, data, thresholds, *, baseline=False, budget_decode=False):
    matched, swapped, profile, styles, gold = data
    result = {}
    for tag, label in ((1, "rock"), (2, "metal")):
        choose = styles == tag
        labels = gold[choose]
        cond = (matched[choose], profile[choose], styles[choose])
        other = (swapped[choose], profile[choose], 3 - styles[choose])
        if baseline:
            before = model.reference(*cond)
            joint = before.transpose(-1, -2) @ model.patterns.T
            wrong_joint = model.reference(*other).transpose(-1, -2) @ model.patterns.T
            decoded = before.sigmoid() >= thresholds[None, None, :, None]
        else:
            joint, wrong_joint = model.joint_logits(*cond), model.joint_logits(*other)
            marginal = joint.softmax(-1) @ model.patterns
            before = torch.logit(marginal.clamp(1e-6, 1 - 1e-6)).transpose(-1, -2)
            bias = torch.logit(thresholds) @ model.patterns.T
            decoded = model.patterns[(joint - bias).argmax(-1)].transpose(-1, -2).bool()
        known, positive = labels >= 0, labels > 0
        decoded &= known
        f1 = 2 * (decoded & positive).sum() / (decoded.sum() + positive.sum()).clamp_min(1)
        possible = compatible_states(labels, model.patterns)
        distribution = joint.softmax(-1)
        paired = {}
        for name, first, second in (("guitar_kick", 1, 2), ("bass_kick", 0, 2), ("bass_guitar", 0, 1)):
            mask = known[:, :, first] & known[:, :, second]
            predicted = distribution @ (model.patterns[:, first] * model.patterns[:, second])
            observed = (positive[:, :, first] & positive[:, :, second]).float()
            paired[name] = float((predicted[mask] - observed[mask]).square().mean())
        matched_nll = event_nll(joint, possible)
        result[label] = {
            "windows": int(choose.sum()), "attack_f1": float(f1),
            "joint_nll": float(matched_nll),
            "swapped_minus_matched_nll": float(event_nll(wrong_joint, possible) - matched_nll),
            "bar_density_mae": float(density_error(before, labels)), "pair_brier": paired,
        }
        if budget_decode and not baseline:
            reference = model.reference(*cond).sigmoid() >= thresholds[None, None, :, None]
            budgets = reference.sum(dim=(2, 3)).flatten().cpu().numpy()
            scores = joint.flatten(0, 1).cpu().numpy()
            attacks = decode_joint_attacks(scores, model.patterns.cpu().numpy(), budgets)
            if not np.array_equal(attacks.sum(axis=(1, 2)), budgets):
                raise ValueError("Joint decoding changed the reference attack count")
            attacks = torch.as_tensor(attacks, device=labels.device).unflatten(0, labels.shape[:2]).bool() & known
            result[label]["budgeted_attack_f1"] = float(
                2 * (attacks & positive).sum() / (attacks.sum() + positive.sum()).clamp_min(1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "reference", "fixed_eval", "base", "adapter", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    base = load_planner(args.base).to(device)
    train, val, test = partitions(args.reference, args.fixed_eval, device)
    extra = new_training_windows(args.shards, device)
    ready = prepare(base, *(torch.cat((x, y)) for x, y in zip((train[0], train[2], train[3]), extra)))
    validation = prepare(base, val[0], val[2], val[3])
    holdout = prepare(base, test[0], test[2], test[3])
    model = JointGroove().to(device)
    model.reference.load_state_dict(load_character_adapter(args.adapter).state_dict())
    thresholds = torch.as_tensor(base.groove_thresholds, device=device)
    baseline_val = evaluate(model, validation, thresholds, baseline=True)
    rhythm, _, profiles, styles, targets = ready
    indices = [(styles == tag).nonzero().flatten() for tag in (1, 2)]
    opt = torch.optim.AdamW(model.decoder.parameters(), lr=0.0015)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        sampled = [ids[torch.randint(len(ids), (8192,), device=device)] for ids in indices]
        for rock, metal in zip(sampled[0].split(96), sampled[1].split(96)):
            ids = torch.cat((rock, metal))
            condition = profiles[ids] + 0.04 * torch.randn_like(profiles[ids])
            output = model.joint_logits(rhythm[ids], condition, styles[ids])
            matching = compatible_states(targets[ids], model.patterns)
            loss = event_nll(output, matching)
            marginals = output.softmax(-1) @ model.patterns
            marginal_logits = torch.logit(marginals.clamp(1e-6, 1 - 1e-6)).transpose(-1, -2)
            loss += 1.5 * density_error(marginal_logits, targets[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        metrics = evaluate(model, validation, thresholds)
        history.append({"epoch": epoch, "metrics": metrics})
        score = sum(row["joint_nll"] + 2 * row["bar_density_mae"] for row in metrics.values())
        if best is None or score < best[0]:
            best = score, epoch, deepcopy(model.state_dict())
        print(f"Epoch {epoch}/{args.epochs}, validation {score:.4f}", flush=True)
    model.load_state_dict(best[2])
    report = {
        "device": str(device),
        "training_windows": {"rock": len(indices[0]), "metal": len(indices[1])},
        "selected_epoch": best[1], "validation_baseline": baseline_val, "history": history,
        "fixed_test": {
            "v6": evaluate(model, holdout, thresholds, baseline=True),
            "joint_groove": evaluate(model, holdout, thresholds, budget_decode=True),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.cpu() for name, value in best[2].items()}, args.out / "character_groove.pt")
    (args.out / "GigaMIDI_Joint_Groove.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["fixed_test"], indent=2))


if __name__ == "__main__":
    main()
