"""Generate a new MIDI pair from a saved pilot checkpoint and a motif JSON."""

import argparse
import json
from pathlib import Path

import torch

from ..model.build import build_model
from ..tokens.vocab import ROLE_RANGE
from .pilot_train import export_pair
from .prototype import load_motif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("motif", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(**state["model_options"])
    model.load_state_dict(state["model"])
    model.to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if state.get("conditioning") == "bar_local":
        from .pilot_local import render

        motif = load_motif(args.motif)
        if any(not ROLE_RANGE["lead"][0] <= note.value <= ROLE_RANGE["lead"][1] for note in motif):
            parser.error("The motif must fit the lead pitch range")
        conditions = render(model, motif, args.out, args.seed, args.device)
        report = {"seed": args.seed, "conditioning": "bar_local", "conditions": conditions}
    else:
        conditions, diagnostics = export_pair(model, args.motif, args.out, args.seed, args.device)
        report = {"seed": args.seed, "conditions": conditions, "paired_accompaniment": diagnostics}
    (args.out / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved MIDI pair to {args.out}", flush=True)


if __name__ == "__main__":
    main()
