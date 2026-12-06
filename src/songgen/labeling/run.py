"""Label all kept songs and report audit statistics (S3 output + S4 audit).

Usage:
  python -m songgen.labeling.run --parquet data/parquet --config configs/labeling.yaml \
      [--K 5] [--T 0] [--seed 0] [--plots 20]
Writes intervals.parquet and plots/ next to the manifests.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.filters import FilterParams, drop_reason
from .cleaning import LabelingParams
from .labeling import label_curve
from .plots import plot_song


def load_params(config: Path, overrides: dict) -> LabelingParams:
    cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
    names = {f.name for f in fields(LabelingParams)}
    cfg = {k: v for k, v in cfg.items() if k in names}
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return LabelingParams(**cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--config", type=Path, default=Path("configs/labeling.yaml"))
    ap.add_argument("--K", type=int)
    ap.add_argument("--T", type=float)
    ap.add_argument("--min-len", type=int, dest="min_len")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plots", type=int, default=20)
    a = ap.parse_args()

    params = load_params(a.config, {"K": a.K, "T": a.T, "min_len": a.min_len})
    print("params:", params)

    songs = pd.read_parquet(a.parquet / "songs.parquet")
    fp = FilterParams()
    reasons = [drop_reason(r, fp) or "" for r in songs.to_dict("records")]
    kept = set(songs.loc[[r == "" for r in reasons], "song_id"])
    print(f"songs kept after filters: {len(kept)}")
    counts = pd.read_parquet(a.parquet / "counts.parquet")
    counts = counts[counts.song_id.isin(kept)]

    rows, per_song = [], []
    plot_dir = a.parquet / "plots"
    plot_dir.mkdir(exist_ok=True)
    plotted = 0
    for song_id, c in zip(counts.song_id, counts.counts):
        c = np.asarray(c)
        if len(c) == 0 or c.max() == 0:
            continue
        res = label_curve(c, params, song_id, a.seed)
        labels = [iv.label for iv in res.intervals]
        raw_runs = int((np.diff(res.raw_levels) != 0).sum() + 1)
        per_song.append({
            "song_id": song_id, "n_bars": len(c), "n_intervals": len(labels),
            "raw_runs": raw_runs, "n_peaks": labels.count("chorus"),
            "has_bridge": "bridge" in labels,
        })
        for iv in res.intervals:
            rows.append({
                "song_id": song_id, "start_bar": iv.start, "end_bar": iv.end,
                "label": iv.label, "level": iv.level, "intensity": iv.intensity,
            })
        if plotted < a.plots:
            safe = song_id.replace("/", "__")[:80]
            plot_song(c, res, song_id, plot_dir / f"{safe}.png")
            plotted += 1

    pd.DataFrame(rows).to_parquet(a.parquet / "intervals.parquet", index=False)
    s = pd.DataFrame(per_song)
    ivs = pd.DataFrame(rows)
    print(f"\nlabeled songs: {len(s)}")
    print(f"intervals per song: mean {s.n_intervals.mean():.1f}, "
          f"median {s.n_intervals.median():.0f}, p10 {s.n_intervals.quantile(.1):.0f}, "
          f"p90 {s.n_intervals.quantile(.9):.0f}")
    print(f"fragmentation (level runs per song): before {s.raw_runs.mean():.1f} "
          f"-> after {s.n_intervals.mean():.1f}")
    print(f"chorus intervals per song: mean {s.n_peaks.mean():.2f}, "
          f"share with >=1 chorus {(s.n_peaks >= 1).mean():.1%}, "
          f"share with >=2 {(s.n_peaks >= 2).mean():.1%}")
    print(f"songs with a bridge: {s.has_bridge.mean():.1%}")
    print("\nlabel frequencies:")
    print(ivs.label.value_counts(normalize=True).round(3).to_string())
    print("\ninterval length (bars) by label:")
    ivs["length"] = ivs.end_bar - ivs.start_bar
    print(ivs.groupby("label").length.describe()[["mean", "50%", "min", "max"]].round(1).to_string())
    print(f"\nplots in {plot_dir}")


if __name__ == "__main__":
    main()
