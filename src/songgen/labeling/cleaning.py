"""Count-curve quantization and cleaning (design plan sections 4.1-4.2).

All functions are pure (no I/O). Randomness comes from an explicit
``random.Random`` so every decision is reproducible and logged.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LabelingParams:
    """Tunable parameters, frozen in P0/S4 and versioned in labeling.yaml."""

    K: int = 5                 # number of levels; top level is the peak
    T: float = 1.0             # dip/spike merge temperature (0 = hard cutoff)
    lam_len: float = 1.0       # length sensitivity
    lam_depth: float = 1.0     # depth sensitivity
    max_dip_len: int = 3       # hard cap on dip/spike length, any temperature
    min_len: int = 4           # minimum interval length in bars
    activity_onsets: int = 2   # onsets per bar for a track to count as active


@dataclass
class MergeDecision:
    kind: str          # "dip", "spike" or "short"
    start: int
    end: int
    from_level: int
    to_level: int
    length: int
    depth: int
    probability: float | None
    merged: bool


@dataclass
class CleaningLog:
    decisions: list[MergeDecision] = field(default_factory=list)


def quantize_levels(counts, K: int) -> list[int]:
    """level = round(K * count / max_count); an all-zero curve stays at 0."""
    counts = [int(c) for c in counts]
    peak = max(counts, default=0)
    if peak <= 0:
        return [0] * len(counts)
    # int(x + 0.5) rounds half up, avoiding Python's banker's rounding
    return [int(K * c / peak + 0.5) for c in counts]


def runs_from_levels(levels) -> list[tuple[int, int, int]]:
    """Group consecutive equal levels into (start, end_exclusive, level)."""
    runs: list[tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(levels) + 1):
        if i == len(levels) or levels[i] != levels[start]:
            runs.append((start, i, levels[start]))
            start = i
    return runs


def merge_probability(length: int, depth: int, params: LabelingParams) -> float:
    """p = exp(-(lam_len*(d-1) + lam_depth*(k-1)) / T); T <= 0 is a hard cutoff."""
    penalty = params.lam_len * (length - 1) + params.lam_depth * (depth - 1)
    if params.T <= 0:
        return 1.0 if penalty <= 0 else 0.0
    return math.exp(-penalty / params.T)


def merge_dips_and_spikes(
    levels, params: LabelingParams, rng: random.Random, log: CleaningLog | None = None
) -> list[int]:
    """Merge short runs whose two neighbours share a level (dips and spikes)."""
    levels = list(levels)
    rejected: set[tuple[int, int, int]] = set()
    changed = True
    while changed:
        changed = False
        runs = runs_from_levels(levels)
        for idx in range(1, len(runs) - 1):
            start, end, level = runs[idx]
            length = end - start
            if length > params.max_dip_len:
                continue
            left, right = runs[idx - 1][2], runs[idx + 1][2]
            if left != right or (start, end, level) in rejected:
                continue
            depth = abs(left - level)
            p = merge_probability(length, depth, params)
            merged = rng.random() < p
            if log is not None:
                log.decisions.append(
                    MergeDecision(
                        "dip" if level < left else "spike",
                        start, end, level, left, length, depth, p, merged,
                    )
                )
            if merged:
                levels[start:end] = [left] * length
                changed = True
                break
            rejected.add((start, end, level))
    return levels


def merge_short_intervals(
    levels, params: LabelingParams, log: CleaningLog | None = None
) -> list[int]:
    """Merge intervals shorter than min_len into the neighbour with the closer level."""
    levels = list(levels)
    while True:
        runs = runs_from_levels(levels)
        if len(runs) <= 1:
            break
        short = [(e - s, i) for i, (s, e, _) in enumerate(runs) if e - s < params.min_len]
        if not short:
            break
        _, i = min(short)  # shortest first, earliest on ties
        start, end, level = runs[i]
        neighbours = []
        if i > 0:
            neighbours.append(runs[i - 1])
        if i < len(runs) - 1:
            neighbours.append(runs[i + 1])
        target = min(neighbours, key=lambda r: (abs(r[2] - level), -(r[1] - r[0])))
        if log is not None:
            log.decisions.append(
                MergeDecision(
                    "short", start, end, level, target[2], end - start,
                    abs(target[2] - level), None, True,
                )
            )
        levels[start:end] = [target[2]] * (end - start)
    return levels


def clean_levels(
    levels, params: LabelingParams, rng: random.Random, log: CleaningLog | None = None
) -> list[int]:
    """Cleaning order from the design: dip/spike merge, then short-interval merge."""
    levels = merge_dips_and_spikes(levels, params, rng, log)
    return merge_short_intervals(levels, params, log)
