"""Diagnostic failure classification for unconstrained model generations.

Dissects and categorizes unconstrained model outputs into an actionable taxonomy:
- BAR_COUNT_MISMATCH (generated bar count != planned bar count)
- TRUNCATED_NO_EOS (hit max token limit before emitting EOS)
- MISSING_DURATION (pitch token not followed by a duration token)
- NON_MONOTONIC_POS (position tokens within a bar rewound or repeated without chord)
- PITCH_BEFORE_POS (pitch emitted before any position token)
- ILLEGAL_ROLE_TOKEN (drum token in pitched role or pitch in drum role)
- EMPTY_GENERATION (immediate EOS or no notes when active)
- OTHER_SYNTAX_ERROR (misplaced tokens, decode ValueError)

Usage:
  python -m songgen.eval.failure_analysis --checkpoint data/runs/drums_bass_v1/best.pt --num-samples 100 --device cpu
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..tokens import vocab as V
from ..tokens.dataset import ChunkRoleDataset
from ..tokens.encode import decode_bars
from ..model.build import build_model


@dataclass
class FailureReport:
    sample_idx: int
    role: str
    label: str
    planned_bars: int
    actual_bars: Optional[int]
    status: str
    error_message: str
    token_count: int
    snippet: str


def diagnose_generation(role: str, planned_bars: int, gen_tokens: list[int]) -> tuple[str, str, Optional[int]]:
    """Diagnose a generated token list and classify into specific error category."""
    if not gen_tokens:
        return "EMPTY_GENERATION", "No tokens generated", 0

    if V.EOS not in gen_tokens:
        return "TRUNCATED_NO_EOS", f"Generated {len(gen_tokens)} tokens without emitting EOS", None

    # Strip everything after EOS
    eos_idx = gen_tokens.index(V.EOS)
    toks = gen_tokens[:eos_idx]

    if not toks:
        return "EMPTY_GENERATION", "Immediate EOS without any events", 0

    bar, cur_pos, last_val, i, n = -1, None, None, 0, len(toks)
    while i < n:
        t = toks[i]
        if t == V.BAR:
            bar, cur_pos, last_val = bar + 1, None, None
            i += 1
        elif V.in_group(t, "pos"):
            p = V.pos_of(t)
            if bar < 0:
                return "PITCH_BEFORE_POS", f"Position token {V.TOKENS[t]} emitted before first BAR at token index {i}", None
            if cur_pos is not None and p <= cur_pos:
                return "NON_MONOTONIC_POS", f"Position {p} <= previous {cur_pos} at bar {bar}, token index {i}", None
            cur_pos, last_val = p, None
            i += 1
        elif role == "drums" and V.in_group(t, "drum"):
            v = V.drum_of(t)
            if cur_pos is None:
                return "PITCH_BEFORE_POS", f"Drum token {V.TOKENS[t]} emitted before position token at index {i}", None
            if last_val is not None and v <= last_val:
                return "NON_MONOTONIC_POS", f"Drum class {v} <= last {last_val} at same position {cur_pos}", None
            last_val = v
            i += 1
        elif role != "drums" and V.in_group(t, "pitch"):
            v = V.pitch_of(t)
            if cur_pos is None:
                return "PITCH_BEFORE_POS", f"Pitch token {V.TOKENS[t]} emitted before position token at index {i}", None
            if last_val is not None and v <= last_val:
                return "NON_MONOTONIC_POS", f"Pitch {v} <= last {last_val} in chord stack at pos {cur_pos}", None
            if i + 1 >= n or not V.in_group(toks[i + 1], "dur"):
                next_tok = V.TOKENS[toks[i + 1]] if i + 1 < n else "<END>"
                return "MISSING_DURATION", f"Pitch {V.TOKENS[t]} followed by {next_tok} instead of duration at index {i}", None
            last_val = v
            i += 2  # skip pitch and dur
        elif role == "drums" and V.in_group(t, "pitch"):
            return "ILLEGAL_ROLE_TOKEN", f"Pitch token {V.TOKENS[t]} emitted inside drum role at index {i}", None
        elif role != "drums" and V.in_group(t, "drum"):
            return "ILLEGAL_ROLE_TOKEN", f"Drum token {V.TOKENS[t]} emitted inside pitched role ({role}) at index {i}", None
        else:
            return "OTHER_SYNTAX_ERROR", f"Unexpected token {V.TOKENS[t]} in state bar={bar}, pos={cur_pos} at index {i}", None

    # Structural final-bar audit:
    if bar >= 0 and cur_pos is None:
        return "PREMATURE_TERMINATION", f"Dangling BAR token at bar {bar} without position or events before EOS", None

    if cur_pos is not None and last_val is None:
        return "PREMATURE_TERMINATION", f"Trailing position POS_{cur_pos} at bar {bar} without note events before EOS", None

    actual_bars = bar + 1
    if actual_bars != planned_bars:
        return "BAR_COUNT_MISMATCH", f"Generated {actual_bars} bars, expected {planned_bars} bars", actual_bars

    # Double check standard decoder and verify every planned bar contains events
    try:
        events, nb = decode_bars(role, toks)
        if nb != planned_bars:
            return "BAR_COUNT_MISMATCH", f"Decoded {nb} bars, expected {planned_bars}", nb
        bars_with_events = set(e.bar for e in events)
        if len(bars_with_events) != planned_bars or (planned_bars - 1) not in bars_with_events:
            missing = [b for b in range(planned_bars) if b not in bars_with_events]
            return "PREMATURE_TERMINATION", f"Bar(s) {missing} contain no events before EOS", len(bars_with_events)
    except Exception as exc:
        return "OTHER_SYNTAX_ERROR", f"Decoder error: {exc}", None

    return "SYNTACTIC_SUCCESS", "Valid generation", actual_bars


def analyze_model(
    checkpoint_path: Path,
    tokens_dir: Path,
    num_samples: int = 100,
    device: str = "cpu",
    temperature: float = 0.9,
    top_p: float = 0.9,
    seed: int = 42,
) -> list[FailureReport]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Loading checkpoint {checkpoint_path} onto {device}...", flush=True)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.config.use_cache = True
    model.eval()

    val_ds = ChunkRoleDataset(tokens_dir, "val", max_len=4096, train=False, seed=seed)
    total_val = len(val_ds)

    # Balance samples across roles
    drums_idx = [i for i in range(total_val) if val_ds.items[i][2] == "drums"]
    bass_idx = [i for i in range(total_val) if val_ds.items[i][2] == "bass"]

    n_per_role = num_samples // 2
    rng = np.random.default_rng(seed)
    sample_indices = (
        rng.choice(drums_idx, size=min(n_per_role, len(drums_idx)), replace=False).tolist()
        + rng.choice(bass_idx, size=min(n_per_role, len(bass_idx)), replace=False).tolist()
    )

    print(f"Generating unconstrained outputs for {len(sample_indices)} validation examples (temp={temperature}, top_p={top_p})...", flush=True)
    reports: list[FailureReport] = []

    for count, idx in enumerate(sample_indices, 1):
        item = val_ds[idx]
        ts = item["target_start"]
        ids = item["input_ids"]
        prompt = ids[:ts]
        role = item["role"]
        label = item["label"]

        len_tok = next(t for t in prompt.tolist() if V.in_group(t, "len"))
        planned_bars = len_tok - V.GROUPS["len"][0] + 1

        with torch.no_grad():
            with torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
                out = model.generate(
                    input_ids=prompt[None].to(device),
                    do_sample=True,
                    top_p=top_p,
                    temperature=temperature,
                    max_new_tokens=350,
                    eos_token_id=V.EOS,
                    pad_token_id=V.PAD,
                    use_cache=True,
                )

        gen = out[0, len(prompt):].tolist()
        status, msg, actual_bars = diagnose_generation(role, planned_bars, gen)

        snippet_toks = [V.TOKENS[t] for t in gen[:24]]
        snippet = " ".join(snippet_toks) + ("..." if len(gen) > 24 else "")

        reports.append(
            FailureReport(
                sample_idx=idx,
                role=role,
                label=label,
                planned_bars=planned_bars,
                actual_bars=actual_bars,
                status=status,
                error_message=msg,
                token_count=len(gen),
                snippet=snippet,
            )
        )

        if count % 10 == 0 or count == len(sample_indices):
            print(f"  Processed {count}/{len(sample_indices)} samples...", flush=True)

    return reports


def print_summary(reports: list[FailureReport]):
    total = len(reports)
    counts = Counter(r.status for r in reports)
    success = counts["SYNTACTIC_SUCCESS"]

    print("\n" + "=" * 70)
    print("UNCONSTRAINED GENERATION FAILURE TAXONOMY REPORT")
    print("=" * 70)
    print(f"Total Evaluated Samples: {total}")
    print(f"Syntactic Success Rate:  {success}/{total} ({success / total:.1%})")
    print("\nOverall Category Breakdown:")
    print("-" * 55)
    print(f"{'Category':<24} | {'Count':<6} | {'Percentage':<10}")
    print("-" * 55)
    for cat, cnt in counts.most_common():
        pct = cnt / total * 100
        print(f"{cat:<24} | {cnt:<6} | {pct:>8.1f}%")

    print("\nRole Breakdown:")
    print("-" * 55)
    by_role = defaultdict(lambda: Counter())
    for r in reports:
        by_role[r.role][r.status] += 1

    for role, role_counts in by_role.items():
        role_total = sum(role_counts.values())
        role_succ = role_counts["SYNTACTIC_SUCCESS"]
        print(f"\n[{role.upper()}] (Valid: {role_succ}/{role_total} = {role_succ / role_total:.1%})")
        for cat, cnt in role_counts.most_common():
            print(f"  - {cat:<22}: {cnt} ({cnt / role_total * 100:.1f}%)")

    # Detailed examples of failures
    failures = [r for r in reports if r.status != "SYNTACTIC_SUCCESS"]
    if failures:
        print("\n" + "=" * 70)
        print("SAMPLE FAILURE DIAGNOSTICS")
        print("=" * 70)
        seen_cats = set()
        for f in failures:
            if f.status not in seen_cats:
                seen_cats.add(f.status)
                print(f"\nCategory: [{f.status}] (Role: {f.role}, Section: {f.label}, Planned: {f.planned_bars} bars)")
                print(f"  Error:   {f.error_message}")
                print(f"  Snippet: {f.snippet}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("data/runs/drums_bass_v1/best.pt"))
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    reports = analyze_model(
        checkpoint_path=args.checkpoint,
        tokens_dir=args.tokens,
        num_samples=args.num_samples,
        device=args.device,
        temperature=args.temp,
        top_p=args.top_p,
    )
    print_summary(reports)


if __name__ == "__main__":
    main()
