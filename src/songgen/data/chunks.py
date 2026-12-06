"""Chunking (S6): cut labeled intervals into chunks of at most 8 bars.

A chunk carries its label, a first-or-continuing flag, normalized intensity
and a tempo bucket. Role mask and per-role densities need the S5 role picks, so
they are filled in later; the density-bucket helpers here are ready for them.

Usage (writes chunks.parquet, splits.parquet):
  python -m songgen.data.chunks --parquet data/parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_BARS = 8
TEMPO_EDGES = [80, 100, 120, 140]  # 5 tempo buckets
N_DENSITY_BUCKETS = 5


@dataclass
class Chunk:
    song_id: str
    start_bar: int
    end_bar: int
    label: str
    first: bool          # first chunk of its interval (else continuing)
    intensity: float
    interval_idx: int

    @property
    def n_bars(self) -> int:
        return self.end_bar - self.start_bar


def chunk_sizes(length: int, max_bars: int = MAX_BARS) -> list[int]:
    """Greedy max_bars pieces (12 -> 8+4). A remainder under 4 bars is merged
    with the previous piece and split evenly (17 -> 8+5+4), so no chunk is tiny."""
    q, r = divmod(length, max_bars)
    sizes = [max_bars] * q + ([r] if r else [])
    if q >= 1 and 0 < r < 4:
        total = max_bars + r
        sizes[-2:] = [(total + 1) // 2, total // 2]
    return sizes


def make_chunks(song_id: str, intervals, max_bars: int = MAX_BARS) -> list[Chunk]:
    """intervals: iterable of (start, end, label, intensity)."""
    chunks = []
    for idx, (start, end, label, intensity) in enumerate(intervals):
        pos = start
        for k, size in enumerate(chunk_sizes(end - start, max_bars)):
            chunks.append(Chunk(song_id, pos, pos + size, label, k == 0, float(intensity), idx))
            pos += size
    return chunks


def tempo_bucket(bpm: float) -> int:
    return int(np.searchsorted(TEMPO_EDGES, bpm, side="right"))


def density_edges(values, n_buckets: int = N_DENSITY_BUCKETS) -> list[float]:
    """Quantile bin edges; compute on the TRAIN split only."""
    qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
    return [float(x) for x in np.quantile(np.asarray(values, dtype=float), qs)]


def bucketize(value: float, edges) -> int:
    return int(np.searchsorted(edges, value, side="right"))


def main():
    import pandas as pd

    from .splits import artist_of, split_of_song

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    a = ap.parse_args()

    ivs = pd.read_parquet(a.parquet / "intervals.parquet")
    songs = pd.read_parquet(a.parquet / "songs.parquet").set_index("song_id")
    rows = []
    for song_id, g in ivs.groupby("song_id", sort=False):
        tb = tempo_bucket(songs.loc[song_id, "tempo_mean"])
        tuples = zip(g.start_bar, g.end_bar, g.label, g.intensity)
        for c in make_chunks(song_id, tuples):
            rows.append({**c.__dict__, "n_bars": c.n_bars, "tempo_bucket": tb,
                         "split": split_of_song(song_id)})
    chunks = pd.DataFrame(rows)
    chunks.to_parquet(a.parquet / "chunks.parquet", index=False)

    sp = pd.DataFrame({"song_id": ivs.song_id.unique()})
    sp["artist"] = sp.song_id.map(artist_of)
    sp["split"] = sp.song_id.map(split_of_song)
    sp.to_parquet(a.parquet / "splits.parquet", index=False)

    print(f"{len(chunks)} chunks from {sp.shape[0]} songs")
    print("songs per split:", sp.split.value_counts().to_dict())
    print("chunks per split:", chunks.split.value_counts().to_dict())
    print("chunk length (bars):", chunks.n_bars.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
