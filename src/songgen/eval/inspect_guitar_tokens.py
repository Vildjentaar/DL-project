"""Inspect guitar training data at note level.

A) Token store (data/tokens_guitar): size, chord-size and duration statistics per role.
B) Raw MIDI (sample of songs): fraction of notes outside each candidate pitch range after
   key normalisation, and how often octave folding turns a small melodic step into a leap.

Usage: python -m songgen.eval.inspect_guitar_tokens [--songs 300]
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..tokens import vocab as V
from ..tokens.encode import decode_bars

CANDIDATE_RANGES = {
    "rhythm": [(40, 88), (36, 88), (40, 95)],
    "lead": [(55, 95), (52, 95), (48, 95), (43, 95)],
}


def token_stats(tokens_dir: Path, per_role: int = 1500, seed: int = 0):
    roles = pd.read_parquet(tokens_dir / "roles_tok.parquet")
    bars = np.memmap(tokens_dir / "bars.bin", dtype=np.uint16, mode="r")
    chunks = pd.read_parquet(tokens_dir / "chunks_tok.parquet")[["song_id", "chunk_idx", "n_bars", "split"]]
    roles = roles.merge(chunks, on=["song_id", "chunk_idx"])
    print("role-chunks per role/split:")
    print(roles.groupby(["role", "split"]).size().unstack(fill_value=0).to_string())
    print()
    for role in ("rhythm", "lead"):
        r = roles[roles.role == role]
        if r.empty:
            print(f"{role}: NO DATA")
            continue
        s = r.sample(min(per_role, len(r)), random_state=seed)
        chord, durs, npb, tpb = Counter(), Counter(), [], []
        for row in s.itertuples():
            toks = bars[row.offset: row.offset + row.length].astype(int)
            evs, nb = decode_bars(role, toks)
            by_pos = Counter((e.bar, e.pos) for e in evs)
            chord.update(by_pos.values())
            durs.update(e.dur for e in evs)
            npb.append(len(evs) / nb)
            tpb.append(row.length / nb)
        total_pos = sum(chord.values())
        print(f"[{role}] {len(r)} chunks | tokens/bar median {np.median(tpb):.0f} p95 {np.percentile(tpb, 95):.0f} "
              f"| chunk length p95 {r.length.quantile(.95):.0f} max {r.length.max()} (cap 4096)")
        print(f"   notes/bar median {np.median(npb):.1f}")
        print("   chord size (notes sharing a position): "
              + ", ".join(f"{k}:{chord[k] / total_pos:.0%}" for k in sorted(chord)[:7]))
        td = sum(durs.values())
        print("   duration share: " + ", ".join(f"{d}:{durs[d] / td:.0%}" for d in V.DUR_BUCKETS))
        print()


def fold_stats(parquet: Path, data: Path, n_songs: int, seed: int = 0):
    import pretty_midi

    picks = pd.read_parquet(parquet / "picks_guitar_v1.parquet")
    picks = picks[picks.role.isin(["rhythm", "lead"])]
    keys = pd.read_parquet(parquet / "keys.parquet").set_index("song_id")
    songs = picks.song_id.drop_duplicates().sample(n_songs, random_state=seed)
    acc = {r: {"pitches": [], "raw_leap": 0, "fold_leap": 0, "steps": 0} for r in ("rhythm", "lead")}
    for sid in songs:
        if sid not in keys.index:
            continue
        shift = int(keys.loc[sid, "shift"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pm = pretty_midi.PrettyMIDI(str(data / sid))
        except Exception:
            continue
        for row in picks[picks.song_id == sid].itertuples():
            notes = sorted(pm.instruments[int(row.track_idxs[0])].notes, key=lambda n: n.start)
            p = np.array([n.pitch + shift for n in notes])
            p = p[(p >= 0) & (p <= 127)]
            if len(p) < 2:
                continue
            a = acc[row.role]
            a["pitches"].append(p)
            folded = np.array([V.fold_pitch(row.role, int(x)) for x in p])
            if row.role == "lead":  # melodic steps only matter for single-line material
                d_raw, d_fold = np.abs(np.diff(p)), np.abs(np.diff(folded))
                small = d_raw <= 4  # a step or a third in the original
                a["steps"] += int(small.sum())
                a["raw_leap"] += int(((d_raw >= 7) & small).sum())
                a["fold_leap"] += int(((d_fold >= 7) & small).sum())
    for role, a in acc.items():
        if not a["pitches"]:
            continue
        allp = np.concatenate(a["pitches"])
        print(f"[{role}] {len(allp):,} notes from {len(a['pitches'])} tracks; "
              f"pitch p1/p50/p99 = {np.percentile(allp, 1):.0f}/{np.percentile(allp, 50):.0f}/{np.percentile(allp, 99):.0f}")
        for lo, hi in CANDIDATE_RANGES[role]:
            out = ((allp < lo) | (allp > hi)).mean()
            print(f"   notes outside {lo}..{hi}: {out:.1%}")
        if role == "lead" and a["steps"]:
            print(f"   small melodic steps (<=4 semitones) that become leaps (>=7) after folding "
                  f"into {V.ROLE_RANGE[role]}: {a['fold_leap'] / a['steps']:.2%} "
                  f"(vs {a['raw_leap'] / a['steps']:.2%} before folding)")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens_guitar"))
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--songs", type=int, default=300)
    a = ap.parse_args()
    if (a.tokens / "roles_tok.parquet").exists():
        print("=== A) token store ===")
        token_stats(a.tokens)
    print("=== B) raw-note range / folding analysis ===")
    fold_stats(a.parquet, a.data, a.songs)


if __name__ == "__main__":
    main()
