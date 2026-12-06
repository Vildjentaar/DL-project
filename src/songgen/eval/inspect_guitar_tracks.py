"""Profile guitar-family tracks in the raw corpus (before any role picking).

Answers: how polyphonic / dense / wide is guitar material, and how much of it
would be clipped by the current role pitch ranges (rhythm 40..88, lead 55..95)?

Usage: python -m songgen.eval.inspect_guitar_tracks
"""

from __future__ import annotations

import pandas as pd

GUITAR_PROGRAMS = {
    24: "nylon", 25: "steel", 26: "jazz", 27: "clean", 28: "muted",
    29: "overdriven", 30: "distortion", 31: "harmonics",
}


def main():
    t = pd.read_parquet("data/parquet/tracks.parquet")
    songs = pd.read_parquet("data/parquet/songs.parquet")
    kept = set(songs.loc[songs.status == "kept", "song_id"])
    t = t[t.song_id.isin(kept) & ~t.is_drum & (t.n_notes >= 16)]
    g = t[t.program.isin(GUITAR_PROGRAMS)].copy()
    g["kind"] = g.program.map(GUITAR_PROGRAMS)

    print(f"kept songs: {len(kept)}; non-drum tracks: {len(t)}; guitar tracks: {len(g)} "
          f"in {g.song_id.nunique()} songs ({g.song_id.nunique() / len(kept):.1%} of songs)")
    per_song = g.groupby("song_id").size()
    print("guitar tracks per song:", per_song.value_counts().sort_index().head(6).to_dict())

    print("\nBy program (tracks, median notes/bar, median polyphony, median pitch_min/max):")
    print(g.groupby("kind").agg(
        tracks=("song_id", "size"), npb=("notes_per_bar", "median"),
        poly=("mean_polyphony", "median"), lo=("pitch_min", "median"), hi=("pitch_max", "median"),
    ).round(2).to_string())

    # Rough functional split by polyphony: chordal vs single-line
    g["play_style"] = pd.cut(g.mean_polyphony, [0, 1.15, 1.8, 99], labels=["mono", "light-chord", "chordal"])
    print("\nStyle by mean polyphony:\n", g.play_style.value_counts().to_string())
    print("\nnotes/bar quartiles per style:")
    print(g.groupby("play_style", observed=True).notes_per_bar.describe(percentiles=[.25, .5, .75]).round(1).to_string())

    # Pitch-range clipping under current folding ranges
    for name, (lo, hi) in {"rhythm": (40, 88), "lead": (55, 95)}.items():
        out = ((g.pitch_min < lo) | (g.pitch_max > hi)).mean()
        print(f"\nfraction of guitar tracks with any note outside {name} range {lo}..{hi}: {out:.1%}")

    # Songs where >=2 guitar tracks exist so a rhythm/lead split is even possible
    print(f"\nsongs with >=2 guitar tracks: {(per_song >= 2).sum()} ({(per_song >= 2).mean():.1%} of guitar songs)")


if __name__ == "__main__":
    main()
