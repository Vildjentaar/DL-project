"""Scan the Lakh Clean folder into Parquet manifests (S1 + S2).

Outputs (in --out):
  songs.parquet   one row per song, with status and drop reason
  tracks.parquet  one row per non-empty track
  counts.parquet  per-bar active-track count arrays, keyed by song_id

Usage:
  python -m songgen.data.scan --data data --out data/parquet [--limit 20]
"""

from __future__ import annotations

import argparse
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .counts import active_track_counts, bar_edges, onsets_per_bar
from .filters import FilterParams, drop_reason

GRID_TOLERANCE_16TH = 0.25  # onset must be within a quarter of a 16th of the grid


def _mean_polyphony(notes) -> float:
    """Total note duration divided by the time covered by at least one note."""
    spans = sorted((n.start, n.end) for n in notes)
    covered, cur_s, cur_e = 0.0, spans[0][0], spans[0][1]
    for s, e in spans[1:]:
        if s > cur_e:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    covered += cur_e - cur_s
    total = sum(e - s for s, e in spans)
    return total / covered if covered > 0 else 0.0


def parse_song(args):
    """Parse one file. Returns (song_row, track_rows, counts_array)."""
    path, rel, min_onsets = args
    song = {"song_id": rel, "artist": rel.split("/")[0], "parse_error": ""}
    try:
        import pretty_midi

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(str(path))

        ts = pm.time_signature_changes
        song["is_4_4"] = all(t.numerator == 4 and t.denominator == 4 for t in ts) and len(ts) <= 1
        _, tempi = pm.get_tempo_changes()
        song["n_tempo_events"] = int(len(tempi))
        song["tempo_mean"] = float(np.mean(tempi)) if len(tempi) else 120.0
        song["tempo_spread"] = (
            float((tempi.max() - tempi.min()) / tempi.mean()) if len(tempi) else 0.0
        )

        end = pm.get_end_time()
        edges = bar_edges(pm.get_downbeats(), end)
        n_bars = len(edges) - 1
        song["n_bars"] = int(n_bars)

        res = pm.resolution
        sixteenth = res / 4
        per_track, track_rows, off_grid, total_onsets = [], [], 0, 0
        for idx, inst in enumerate(pm.instruments):
            if not inst.notes:
                continue
            onsets = np.array([n.start for n in inst.notes])
            ticks = np.array([pm.time_to_tick(t) for t in onsets])
            dev = np.abs(ticks - np.round(ticks / sixteenth) * sixteenth) / sixteenth
            off_grid += int((dev > GRID_TOLERANCE_16TH).sum())
            total_onsets += len(onsets)

            per_bar = onsets_per_bar(onsets, edges)
            per_track.append(per_bar)
            pitches = [n.pitch for n in inst.notes]
            track_rows.append(
                {
                    "song_id": rel,
                    "track_idx": idx,
                    "name": inst.name,
                    "program": int(inst.program),
                    "is_drum": bool(inst.is_drum),
                    "n_notes": len(inst.notes),
                    "pitch_min": min(pitches),
                    "pitch_max": max(pitches),
                    "mean_polyphony": _mean_polyphony(inst.notes),
                    "notes_per_bar": len(inst.notes) / max(n_bars, 1),
                }
            )
        song["n_nonempty_tracks"] = len(track_rows)
        song["grid_fit"] = 1.0 - off_grid / total_onsets if total_onsets else 0.0
        counts = active_track_counts(per_track, min_onsets)
        return song, track_rows, counts
    except Exception as exc:  # corrupt files are a normal drop reason
        song.update(
            parse_error=f"{type(exc).__name__}: {exc}"[:200],
            is_4_4=False, n_tempo_events=0, tempo_mean=0.0, tempo_spread=0.0,
            n_bars=0, n_nonempty_tracks=0, grid_fit=0.0,
        )
        return song, [], np.zeros(0, dtype=np.int32)


def scan(data_dir: Path, out_dir: Path, limit: int | None, workers: int, min_onsets: int):
    files = sorted(data_dir.rglob("*.mid")) + sorted(data_dir.rglob("*.midi"))
    files = [f for f in files if f.is_file()]
    if limit:
        files = files[:limit]
    jobs = [(f, f.relative_to(data_dir).as_posix(), min_onsets) for f in files]
    print(f"Scanning {len(jobs)} files with {workers} workers")

    songs, tracks, counts = [], [], []
    with Pool(workers) as pool:
        for i, (song, trows, cnt) in enumerate(pool.imap(parse_song, jobs, chunksize=16), 1):
            songs.append(song)
            tracks.extend(trows)
            counts.append({"song_id": song["song_id"], "counts": cnt.tolist()})
            if i % 1000 == 0:
                print(f"  {i}/{len(jobs)}")

    params = FilterParams()
    songs_df = pd.DataFrame(songs)
    songs_df["drop_reason"] = [drop_reason(s, params) or "" for s in songs]
    songs_df["status"] = np.where(songs_df["drop_reason"] == "", "kept", "dropped")

    out_dir.mkdir(parents=True, exist_ok=True)
    songs_df.to_parquet(out_dir / "songs.parquet", index=False)
    pd.DataFrame(tracks).to_parquet(out_dir / "tracks.parquet", index=False)
    pd.DataFrame(counts).to_parquet(out_dir / "counts.parquet", index=False)

    print("\nDrop-reason histogram:")
    print(songs_df["drop_reason"].replace("", "kept").value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/parquet"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-onsets", type=int, default=2)
    a = ap.parse_args()
    scan(a.data, a.out, a.limit, a.workers, a.min_onsets)


if __name__ == "__main__":
    main()
