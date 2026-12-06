"""Standardized evaluation benchmark for multi-track MIDI generation.

Evaluates checkpoints against the fixed 100-sample regression suite (data/eval/regression_100.json).
Records exact checkpoint, decoding settings, sample IDs, seeds, validator version, and sample count.
Renders representative generated audio samples for direct listening.

Usage:
  python -m songgen.eval.benchmark --checkpoint data/runs/drums_bass_v1/best.pt --mode constrained --render-audio
  python -m songgen.eval.benchmark --checkpoint data/runs/drums_bass_v1/best.pt --mode unconstrained
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from ..tokens import vocab as V
from ..tokens.dataset import ChunkRoleDataset
from ..tokens.encode import decode_bars
from ..model.build import build_model
from ..model.generate import calculate_generation_budget, generate_chunk
from ..model.constrained import GrammarLogitsProcessor
from .failure_analysis import diagnose_generation
from ..render.synth import render_events_to_wav

VALIDATOR_VERSION = "1.1.0"


@dataclass
class SampleResult:
    index: int
    song_id: str
    chunk_idx: int
    role: str
    label: str
    planned_bars: int
    actual_bars: Optional[int]
    status: str
    error_message: str
    token_count: int
    audio_path: Optional[str] = None


def run_benchmark(
    checkpoint_path: Path,
    tokens_dir: Path,
    suite_path: Path,
    mode: str = "constrained",
    device: str = "cpu",
    temperature: float = 0.9,
    top_p: float = 0.9,
    seed: int = 42,
    render_audio: bool = False,
    audio_dir: Optional[Path] = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    suite_path = Path(suite_path)
    with open(suite_path, "r") as f:
        suite = json.load(f)

    samples = suite["samples"]
    print(f"Loaded regression suite '{suite_path.name}' ({len(samples)} samples)", flush=True)

    print(f"Loading checkpoint {checkpoint_path} on {device}...", flush=True)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    step = ckpt.get("step", "unknown")
    val_loss = ckpt.get("val_loss", None)

    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.config.use_cache = True
    model.eval()

    val_ds = ChunkRoleDataset(tokens_dir, "val", max_len=4096, train=False, seed=seed)

    if render_audio and audio_dir is not None:
        audio_dir.mkdir(parents=True, exist_ok=True)

    results: List[SampleResult] = []
    use_constraints = (mode == "constrained")

    print(f"Running {mode.upper()} benchmark (temp={temperature}, top_p={top_p}, seed={seed})...", flush=True)

    for i, s in enumerate(samples, 1):
        idx = s["index"]
        item = val_ds[idx]
        prompt = item["input_ids"][:item["target_start"]].to(device)
        role = s["role"]
        planned_bars = s["n_bars"]
        label = s["label"]
        budget = calculate_generation_budget(role, planned_bars)

        if use_constraints:
            from transformers import LogitsProcessorList
            processors = LogitsProcessorList([
                GrammarLogitsProcessor(role=role, planned_bars=planned_bars, target_start=len(prompt))
            ])
        else:
            processors = None

        with torch.no_grad():
            with torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
                out = model.generate(
                    input_ids=prompt[None],
                    do_sample=True,
                    top_p=top_p,
                    temperature=temperature,
                    max_new_tokens=budget,
                    eos_token_id=V.EOS,
                    pad_token_id=V.PAD,
                    logits_processor=processors,
                    use_cache=True,
                )

        gen_tokens = out[0, len(prompt):].tolist()
        status, msg, actual_bars = diagnose_generation(role, planned_bars, gen_tokens)

        # Synthesize audio for first 5 of each role if render_audio is set
        audio_path_str = None
        if render_audio and audio_dir is not None and (len([r for r in results if r.role == role]) < 5):
            if V.EOS in gen_tokens:
                clean_toks = gen_tokens[:gen_tokens.index(V.EOS)]
            else:
                clean_toks = gen_tokens
            try:
                events, _ = decode_bars(role, clean_toks)
                wav_file = audio_dir / f"{mode}_{role}_{label}_{planned_bars}bars_idx{idx}.wav"
                render_events_to_wav(role, events, wav_file, tempo=120.0)
                audio_path_str = str(wav_file)
            except Exception:
                pass

        results.append(
            SampleResult(
                index=idx,
                song_id=s["song_id"],
                chunk_idx=s["chunk_idx"],
                role=role,
                label=label,
                planned_bars=planned_bars,
                actual_bars=actual_bars,
                status=status,
                error_message=msg,
                token_count=len(gen_tokens),
                audio_path=audio_path_str,
            )
        )

        if i % 10 == 0 or i == len(samples):
            succ = sum(1 for r in results if r.status == "SYNTACTIC_SUCCESS")
            print(f"  Processed {i}/{len(samples)} samples... Current valid: {succ}/{i} ({succ/i:.1%})", flush=True)

    counts = Counter(r.status for r in results)
    total = len(results)
    success = counts["SYNTACTIC_SUCCESS"]

    report = {
        "benchmark_metadata": {
            "checkpoint": str(checkpoint_path),
            "step": step,
            "val_loss": val_loss,
            "mode": mode,
            "decoding": {
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "budget_strategy": "dynamic_empirical",
            },
            "validator_version": VALIDATOR_VERSION,
            "suite_file": str(suite_path),
            "sample_count": total,
        },
        "summary": {
            "syntactic_success_count": success,
            "total_samples": total,
            "validity_rate": success / total if total > 0 else 0.0,
            "categories": dict(counts),
        },
        "results": [asdict(r) for r in results],
    }

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("data/runs/drums_bass_v1/best.pt"))
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    ap.add_argument("--suite", type=Path, default=Path("data/eval/regression_100.json"))
    ap.add_argument("--mode", type=str, choices=["constrained", "unconstrained"], default="constrained")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--render-audio", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("data/eval"))
    args = ap.parse_args()

    audio_dir = args.out_dir / "audio" if args.render_audio else None
    report = run_benchmark(
        checkpoint_path=args.checkpoint,
        tokens_dir=args.tokens,
        suite_path=args.suite,
        mode=args.mode,
        device=args.device,
        temperature=args.temp,
        top_p=args.top_p,
        seed=args.seed,
        render_audio=args.render_audio,
        audio_dir=audio_dir,
    )

    # Compute detailed breakdowns
    by_role = defaultdict(lambda: Counter())
    by_bars = defaultdict(lambda: Counter())
    by_sec = defaultdict(lambda: Counter())
    for r in report["results"]:
        by_role[r["role"]][r["status"]] += 1
        by_bars[r["planned_bars"]][r["status"]] += 1
        by_sec[r["label"]][r["status"]] += 1

    report["summary"]["by_role"] = {k: dict(v) for k, v in by_role.items()}
    report["summary"]["by_bars"] = {k: dict(v) for k, v in by_bars.items()}
    report["summary"]["by_section"] = {k: dict(v) for k, v in by_sec.items()}

    out_file = args.out_dir / f"benchmark_{args.mode}_step{report['benchmark_metadata']['step']}.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print(f"BENCHMARK RESULTS: {args.mode.upper()}")
    print("=" * 70)
    print(f"Checkpoint Step:     {report['benchmark_metadata']['step']}")
    print(f"Sample Count:        {report['summary']['total_samples']}")
    print(f"Validity Rate:       {report['summary']['syntactic_success_count']}/{report['summary']['total_samples']} ({report['summary']['validity_rate']:.1%})")
    print("\nCategory Breakdown:")
    for cat, cnt in report['summary']['categories'].items():
        print(f"  - {cat:<24}: {cnt}")

    print("\nBreakdown by Role:")
    for role, rc in by_role.items():
        succ = rc["SYNTACTIC_SUCCESS"]
        tot = sum(rc.values())
        print(f"  [{role.upper()}]: {succ}/{tot} ({succ/tot:.1%}) valid | Failures: {[k for k in rc if k != 'SYNTACTIC_SUCCESS']}")

    print("\nBreakdown by Bar Count:")
    for nb in sorted(by_bars.keys()):
        bc = by_bars[nb]
        succ = bc["SYNTACTIC_SUCCESS"]
        tot = sum(bc.values())
        print(f"  [{nb} bars]: {succ}/{tot} ({succ/tot:.1%}) valid")

    print("\nBreakdown by Section:")
    for sec in sorted(by_sec.keys()):
        sc = by_sec[sec]
        succ = sc["SYNTACTIC_SUCCESS"]
        tot = sum(sc.values())
        print(f"  [{sec}]: {succ}/{tot} ({succ/tot:.1%}) valid")

    print(f"\nDetailed audit saved to {out_file}")


if __name__ == "__main__":
    main()
