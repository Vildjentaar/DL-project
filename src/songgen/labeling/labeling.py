"""Peak-anchored sweep labeling (design plan section 4.3). Pure functions, no I/O."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from .cleaning import (
    CleaningLog,
    LabelingParams,
    clean_levels,
    quantize_levels,
    runs_from_levels,
)

CHORUS, VERSE, BRIDGE, INTRO, OUTRO = "chorus", "verse", "bridge", "intro", "outro"


def label_interval_levels(interval_levels: list[int]) -> list[str]:
    """Label a sequence of interval levels (adjacent levels differ).

    1. Peak intervals (max level) are chorus and fixed.
    2. Sweep outward from each peak; compare each interval with its inner
       neighbour: rise = chorus, fall = verse. A sweep stops at the next peak.
    3. Between two peaks, disagreeing labels give bridge.
    4. A verse at either end becomes intro / outro.
    """
    n = len(interval_levels)
    if n == 0:
        return []
    top = max(interval_levels)
    peaks = [i for i, lv in enumerate(interval_levels) if lv == top]
    peak_set = set(peaks)
    votes: list[list[str]] = [[] for _ in range(n)]

    def sweep(peak: int, step: int) -> None:
        i = peak + step
        while 0 <= i < n and i not in peak_set:
            inner = interval_levels[i - step]
            votes[i].append(CHORUS if interval_levels[i] > inner else VERSE)
            i += step

    for p in peaks:
        sweep(p, +1)
        sweep(p, -1)

    labels: list[str] = []
    for i in range(n):
        if i in peak_set:
            labels.append(CHORUS)
        elif len(set(votes[i])) == 1:
            labels.append(votes[i][0])
        else:
            labels.append(BRIDGE)

    if labels[0] == VERSE:
        labels[0] = INTRO
    if labels[-1] == VERSE:
        labels[-1] = OUTRO if n > 1 or labels[0] != INTRO else INTRO
    return labels


@dataclass
class Interval:
    start: int            # bar index, inclusive
    end: int              # bar index, exclusive
    label: str
    level: int
    intensity: float      # mean count / song max count

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class LabelResult:
    raw_levels: list[int]
    cleaned_levels: list[int]
    intervals: list[Interval]
    log: CleaningLog = field(default_factory=CleaningLog)


def song_seed(song_id: str, run_seed: int) -> int:
    """Stable per-song seed from a hash of the song id and the run seed."""
    digest = hashlib.sha256(f"{song_id}|{run_seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def label_curve(
    counts,
    params: LabelingParams | None = None,
    song_id: str = "",
    run_seed: int = 0,
) -> LabelResult:
    """Full pipeline: quantize, clean, group into intervals, label."""
    params = params or LabelingParams()
    counts = [int(c) for c in counts]
    rng = random.Random(song_seed(song_id, run_seed))
    log = CleaningLog()

    raw = quantize_levels(counts, params.K)
    cleaned = clean_levels(raw, params, rng, log)
    runs = runs_from_levels(cleaned)
    labels = label_interval_levels([lv for _, _, lv in runs])

    peak = max(counts, default=0)
    intervals = []
    for (start, end, level), label in zip(runs, labels):
        mean = sum(counts[start:end]) / max(end - start, 1)
        intervals.append(
            Interval(start, end, label, level, mean / peak if peak else 0.0)
        )
    return LabelResult(raw, cleaned, intervals, log)
