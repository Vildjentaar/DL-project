"""Deterministic role pre-filter (S5 step 1, no LLM).

Drums: all drum-channel tracks merge into the drums role. Bass: a low-register,
near-monophonic track on a bass program (32-39) or named "bass". Rhythm and
lead are left to the LLM; until its picks exist, datasets contain drums + bass
only (partial role sets are allowed by design).

Usage: python -m songgen.data.roles_rules --parquet data/parquet
Writes picks.parquet (song_id, role, track_idxs, source).
"""

from __future__ import annotations

import argparse
from pathlib import Path

MIN_DRUM_NOTES = 16
MIN_BASS_NOTES = 16


def pick_drums(tracks) -> list[int]:
    return [int(r.track_idx) for r in tracks.itertuples()
            if r.is_drum and r.n_notes >= MIN_DRUM_NOTES]


def pick_bass(tracks) -> list[int]:
    cands = []
    for r in tracks.itertuples():
        if r.is_drum or r.n_notes < MIN_BASS_NOTES:
            continue
        named = "bass" in str(r.name).lower()
        if (32 <= r.program <= 39 or named) and r.mean_polyphony <= 1.5 and r.pitch_max <= 72:
            cands.append(r)
    if not cands:
        return []
    return [int(max(cands, key=lambda r: r.n_notes).track_idx)]


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    a = ap.parse_args()
    tracks = pd.read_parquet(a.parquet / "tracks.parquet")
    rows = []
    for song_id, g in tracks.groupby("song_id", sort=False):
        for role, idxs in (("drums", pick_drums(g)), ("bass", pick_bass(g))):
            if idxs:
                rows.append({"song_id": song_id, "role": role, "track_idxs": idxs, "source": "rules"})
    df = pd.DataFrame(rows)
    df.to_parquet(a.parquet / "picks.parquet", index=False)
    print(df.groupby("role").song_id.nunique().to_string())


if __name__ == "__main__":
    main()
