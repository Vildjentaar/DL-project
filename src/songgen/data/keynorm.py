"""Key estimation and normalization (S6).

Krumhansl-Schmuckler profiles on a duration-weighted pitch-class histogram of
non-drum notes. Songs are transposed to C major or A minor; the original key
is kept for rendering.

Usage (writes keys.parquet): python -m songgen.data.keynorm --parquet data/parquet
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PC_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MINOR_TARGET_TONIC = 9  # A minor, the relative minor of C major


def estimate_key(pc_hist) -> tuple[int, str, float]:
    """Return (tonic pitch class, 'major'|'minor', correlation)."""
    h = np.asarray(pc_hist, dtype=float)
    if h.sum() <= 0 or h.std() == 0:
        return 0, "major", 0.0
    best = (0, "major", -2.0)
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            r = np.corrcoef(h, np.roll(prof, tonic))[0, 1]
            if r > best[2]:
                best = (tonic, mode, float(r))
    return best


def wrap_semitones(x: int) -> int:
    """Map a shift to the range [-6, 5]."""
    return (x + 6) % 12 - 6


def transpose_shift(tonic: int, mode: str) -> int:
    """Smallest semitone shift that moves the key to C major / A minor."""
    target = 0 if mode == "major" else MINOR_TARGET_TONIC
    return wrap_semitones(target - tonic)


def pitch_class_histogram(pm) -> np.ndarray:
    """Duration-weighted pitch-class histogram over all non-drum notes."""
    h = np.zeros(12)
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            h[n.pitch % 12] += max(n.end - n.start, 1e-3)
    return h


def _analyze(args):
    path, song_id = args
    try:
        import warnings

        import pretty_midi

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(str(path))
        tonic, mode, corr = estimate_key(pitch_class_histogram(pm))
        return {
            "song_id": song_id, "tonic": tonic, "mode": mode, "key_corr": corr,
            "key_name": f"{PC_NAMES[tonic]} {mode}", "shift": transpose_shift(tonic, mode),
        }
    except Exception:
        return None


def main():
    import pandas as pd

    from .filters import FilterParams, drop_reason

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()

    songs = pd.read_parquet(a.parquet / "songs.parquet")
    fp = FilterParams()
    ok = [drop_reason(r, fp) is None for r in songs.to_dict("records")]
    ids = songs.loc[ok, "song_id"].tolist()
    print(f"estimating keys for {len(ids)} songs")
    with Pool(a.workers) as pool:
        rows = [r for r in pool.imap(_analyze, [(a.data / i, i) for i in ids], chunksize=16) if r]
    df = pd.DataFrame(rows)
    df.to_parquet(a.parquet / "keys.parquet", index=False)
    print(df["mode"].value_counts().to_string())
    print(f"median key correlation: {df.key_corr.median():.2f}")


if __name__ == "__main__":
    main()
