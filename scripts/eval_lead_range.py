"""Compare lead-guitar pitch handling strategies on real notes.

Strategies, for several candidate ranges (lo, 95):
  fold   : per-note octave folding (current behaviour)
  shift  : shift the whole track by the octave that puts most notes in range, then fold stragglers

Metrics (lead tracks, key-normalised):
  out%   : notes needing any folding after the strategy's transform
  leap%  : small original steps (<=4 semitones) that become leaps (>=7)
  moved% : notes whose absolute pitch class octave changed vs the original (information moved)

Usage: python scripts/eval_lead_range.py [n_songs]
"""
import sys
import warnings

import numpy as np
import pandas as pd
import pretty_midi

from songgen.tokens import vocab as V

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
RANGES = [(55, 95), (48, 95), (43, 95), (40, 95)]

picks = pd.read_parquet("data/parquet/picks_guitar_v1.parquet")
picks = picks[picks.role == "lead"]
keys = pd.read_parquet("data/parquet/keys.parquet").set_index("song_id")
songs = picks.song_id.drop_duplicates().sample(min(N, picks.song_id.nunique()), random_state=1)

tracks = []
for sid in songs:
    if sid not in keys.index:
        continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(f"data/{sid}")
    except Exception:
        continue
    r = picks[picks.song_id == sid].iloc[0]
    notes = sorted(pm.instruments[int(r.track_idxs[0])].notes, key=lambda n: n.start)
    p = np.array([n.pitch + int(keys.loc[sid, "shift"]) for n in notes])
    p = p[(p >= 0) & (p <= 127)]
    if len(p) >= 8:
        tracks.append(p)
print(f"{len(tracks)} lead tracks, {sum(len(t) for t in tracks):,} notes")


def fold(p, lo, hi):
    p = p.copy()
    while (p < lo).any():
        p[p < lo] += 12
    while (p > hi).any():
        p[p > hi] -= 12
    return p


def best_shift(p, lo, hi):
    cands = range(-36, 37, 12)
    return max(cands, key=lambda k: (((p + k >= lo) & (p + k <= hi)).mean(), -abs(k)))


print(f"{'range':>9} {'strategy':>8} {'out%':>7} {'leap%':>7} {'moved%':>7}")
for lo, hi in RANGES:
    for strat in ("fold", "shift"):
        out = steps = leaps = moved = total = 0
        for p in tracks:
            q = p + (best_shift(p, lo, hi) if strat == "shift" else 0)
            out += int(((q < lo) | (q > hi)).sum())
            f = fold(q, lo, hi)
            d0, d1 = np.abs(np.diff(p)), np.abs(np.diff(f))
            small = d0 <= 4
            steps += int(small.sum())
            leaps += int(((d1 >= 7) & small).sum())
            moved += int((f != p).sum())
            total += len(p)
        print(f"{lo:>4}..{hi:<4} {strat:>8} {out / total:7.1%} {leaps / steps:7.2%} {moved / total:7.1%}")
