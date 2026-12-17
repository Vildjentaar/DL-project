"""Compare checkpoint conditioning on the same validation split."""

import argparse
import json
from pathlib import Path

import torch

from ..model.build import build_model
from .pilot_train import measure, sample_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    windows = [dict(row, split="val") for row in json.loads(args.data.read_bytes()) if row["split"] == args.split]
    if not windows:
        parser.error(f"No examples found for split {args.split}")
    shifts = (1, 3)
    batches = {shift: sample_sets(windows, shift=shift)["val"] for shift in shifts}
    result = {"split": args.split, "tracks": len({row["track_id"] for row in windows}), "checkpoints": {}}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(**state["model_options"]).to(args.device)
        model.load_state_dict(state["model"])
        scores = {}
        for shift, rows in batches.items():
            score = measure(model, rows, 4, args.device, shift=shift)
            shifted = score["shifted_one_bar" if shift == 1 else f"shifted_{shift}_bars"]
            scores[str(shift)] = {**score, "shifted_minus_aligned": shifted - score["aligned"]}
        result["checkpoints"][path.parent.name] = scores
        print(f"{path.parent.name}: {scores}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
