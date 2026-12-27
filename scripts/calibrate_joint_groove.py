"""Calibrate V2b groove thresholds on a composition-disjoint validation subdivision."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from finetune_band_planner_joint_groove import ROLE_PAIRS, sha256
from songgen.cover.band_cover import load_planner
from songgen.cover.band_train import partitions


ROLES = ("bass", "guitar", "kick", "snare", "hi_hat")


def scores(predicted, target):
    observed = target >= 0
    gold = target > 0

    def f1(p, g, mask):
        return 2 * int((p & g & mask).sum()) / max(1, int((p & mask).sum()) + int((g & mask).sum()))

    role_scores = {name: f1(predicted[:, :, ix], gold[:, :, ix], observed[:, :, ix])
                   for ix, name in enumerate(ROLES)}
    pair_scores = {name: f1(predicted[:, :, a] & predicted[:, :, b], gold[:, :, a] & gold[:, :, b],
                            observed[:, :, a] & observed[:, :, b])
                   for name, (a, b) in ROLE_PAIRS.items()}
    return {"individual": f1(predicted, gold, observed), "roles": role_scores, "pairs": pair_scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.dataset.with_name("windows.json").read_text(encoding="utf-8"))
    with np.load(args.dataset) as data:
        split = data["split"]
    if len(split) != len(manifest) or any(int(row["split"]) != split[i] for i, row in enumerate(manifest)):
        raise ValueError("Manifest and cached data disagree")
    group = [row["group_key_v2"] for row, part in zip(manifest, split) if part == 1]
    groups = sorted(set(group), key=lambda key: hashlib.sha256(f"joint-groove-calibration:{key}".encode()).digest())
    development = set(groups[:len(groups)//2])
    dev = np.array([identity in development for identity in group])
    if not dev.any() or dev.all():
        raise ValueError("Both validation subsets require distinct compositions")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val, _ = partitions(args.dataset, None, device)
    x, _, target, styles = val
    model = load_planner(args.checkpoint).to(device).eval()
    with torch.inference_mode():
        probs = torch.cat([model(lead, style)[1].sigmoid().cpu()
                           for lead, style in zip(x.split(64), styles.split(64))]).numpy()
    target = target.cpu().numpy()
    base = [float(v) for v in model.groove_thresholds]

    def measure(thresholds, mask):
        prediction = probs[mask] >= np.asarray(thresholds)[None, None, :, None]
        return scores(prediction, target[mask])

    def objective(result):
        return result["individual"] + 0.5 * sum(result["pairs"].values())

    dev_base = measure(base, dev)
    chosen, current = list(base), dev_base
    for _ in range(2):
        for role in (0, 1, 2):
            for shift in (-0.06, -0.03, 0.03, 0.06):
                proposed = list(chosen)
                proposed[role] = min(0.9, max(0.1, round(base[role] + shift, 3)))
                result = measure(proposed, dev)
                if (result["individual"] >= dev_base["individual"] - 0.001
                        and all(result["roles"][k] >= v - 0.005 for k, v in dev_base["roles"].items())
                        and all(result["pairs"][k] >= v for k, v in dev_base["pairs"].items())
                        and objective(result) > objective(current)):
                    chosen, current = proposed, result

    hold_base = measure(base, ~dev)
    hold_candidate = measure(chosen, ~dev)
    passed = (chosen != base and hold_candidate["individual"] >= hold_base["individual"] - 0.001
              and all(hold_candidate["roles"][k] >= v - 0.005 for k, v in hold_base["roles"].items())
              and all(hold_candidate["pairs"][k] >= v for k, v in hold_base["pairs"].items())
              and objective(hold_candidate) > objective(hold_base))
    report = {"scope": "Grouped subdivisions of existing validation, not a new held-out test",
              "source_checkpoint_sha256": sha256(args.checkpoint),
              "development_groups": len(development), "hold_groups": len(groups) - len(development),
              "development_windows": int(dev.sum()), "hold_windows": int((~dev).sum()),
              "base_thresholds": base, "development_selected_thresholds": chosen,
              "development": {"baseline": dev_base, "candidate": current},
              "hold": {"baseline": hold_base, "candidate": hold_candidate}, "passed": passed}
    if passed:
        path = args.output / "band_planner_v2b_joint_thresholds.pt"
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        checkpoint["groove_thresholds"] = chosen
        torch.save(checkpoint, path)
        report["candidate_checkpoint_sha256"] = sha256(path)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
