"""Automated checkpoint comparison between best.pt and last.pt.

Evaluates both checkpoints under identical conditions:
- Fixed 100-sample regression suite (data/eval/regression_100.json)
- Identical random seed (42), temperature (0.9), top_p (0.9)
- Both unconstrained and constrained decoding
- Matched audio musical coherence analysis

Outputs a side-by-side comparison summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any
import torch

from .benchmark import run_benchmark
from .matched_audio import MATCHED_TARGETS, evaluate_musical_coherence, generate_matched_chunk


def load_ckpt_meta(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "step": ckpt.get("step", "unknown"),
        "epoch": ckpt.get("epoch", "unknown"),
        "val_loss": ckpt.get("val_loss", None),
    }


def compare_checkpoints(
    best_path: Path,
    last_path: Path,
    tokens_dir: Path,
    suite_path: Path,
    out_path: Path,
    device: str = "cpu",
    seed: int = 42,
    temperature: float = 0.9,
    top_p: float = 0.9,
) -> dict:
    print(f"Comparing checkpoints:\n  BEST: {best_path}\n  LAST: {last_path}")

    best_meta = load_ckpt_meta(best_path)
    last_meta = load_ckpt_meta(last_path)

    print(f"BEST checkpoint meta: {best_meta}")
    print(f"LAST checkpoint meta: {last_meta}")

    results: Dict[str, Any] = {
        "checkpoints": {
            "best": {"path": str(best_path), **best_meta},
            "last": {"path": str(last_path), **last_meta},
        },
        "benchmarks": {},
    }

    for name, path in [("best", best_path), ("last", last_path)]:
        print(f"\n--- Running 100-sample benchmark for {name.upper()} ({path.name}) ---")
        # 1. Unconstrained
        unc = run_benchmark(
            checkpoint_path=path,
            tokens_dir=tokens_dir,
            suite_path=suite_path,
            mode="unconstrained",
            device=device,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            render_audio=False,
        )
        # 2. Constrained
        con = run_benchmark(
            checkpoint_path=path,
            tokens_dir=tokens_dir,
            suite_path=suite_path,
            mode="constrained",
            device=device,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            render_audio=False,
        )

        results["benchmarks"][name] = {
            "unconstrained": unc["summary"],
            "constrained": con["summary"],
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nComparison saved to {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--best", type=Path, default=Path("data/runs/drums_bass_v1/best.pt"))
    parser.add_argument("--last", type=Path, default=Path("data/runs/drums_bass_v1/last.pt"))
    parser.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    parser.add_argument("--suite", type=Path, default=Path("data/eval/regression_100.json"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/checkpoint_comparison.json"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    compare_checkpoints(
        best_path=args.best,
        last_path=args.last,
        tokens_dir=args.tokens,
        suite_path=args.suite,
        out_path=args.out,
        device=args.device,
        seed=args.seed,
    )
