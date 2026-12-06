"""Deterministic guitar role picker (rhythm guitar / lead guitar).

The S5 LLM roles are *functional* (rhythm may be a piano, lead a vocal line). The
guitar models need guitar material, so this picker restricts candidates to GM guitar
programs (24-31) and decides rhythm vs lead from measurable properties:

  * name hints ("lead", "solo", "melody" vs "rhythm", "chord", "strum")
  * mean polyphony (chordal -> rhythm, single-line -> lead)

It abstains rather than guesses: a track whose polyphony sits between the two
thresholds with no name hint is left unassigned. Output uses the same schema as
picks.parquet so build_tokens can consume it via --picks.

Usage: python -m songgen.data.roles_guitar --parquet data/parquet
Writes picks_guitar_v1.parquet = existing drums/bass picks + guitar picks.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

GUITAR_PROGRAMS = range(24, 32)
MIN_GUITAR_NOTES = 32
LEAD_MAX_POLY = 1.35      # at or below: single-line
RHYTHM_MIN_POLY = 1.60    # at or above: chordal
SOURCE = "guitar_rules_v1"

_LEAD_NAME = re.compile(r"lead|solo|melod|\blick|\bfill", re.I)
_RHYTHM_NAME = re.compile(r"rhythm|rhy\b|chord|strum|comp\b|backing", re.I)


def _name(r) -> str:
    n = getattr(r, "name", "")
    return n if isinstance(n, str) else ""


def pick_guitar_roles(tracks, exclude=()) -> dict[str, int]:
    """Return {"rhythm": track_idx, "lead": track_idx} for the roles that can be assigned.

    `tracks` is the per-song slice of tracks.parquet. `exclude` holds track indices
    already used by other roles (drums/bass).
    """
    cands = [r for r in tracks.itertuples()
             if not r.is_drum and r.program in GUITAR_PROGRAMS
             and r.n_notes >= MIN_GUITAR_NOTES and int(r.track_idx) not in set(exclude)]
    if not cands:
        return {}

    def is_lead_like(r):
        if r.program == 28:
            # GM 28 = Electric Guitar (muted). Exclude by default to avoid palm-mute
            # chug contamination in the lead pool, unless it explicitly functions
            # melodically as indicated by a lead name hint.
            return bool(_LEAD_NAME.search(_name(r)) and not _RHYTHM_NAME.search(_name(r)) and r.mean_polyphony <= LEAD_MAX_POLY)
        return r.mean_polyphony <= LEAD_MAX_POLY

    def is_rhythm_like(r):
        return r.mean_polyphony >= RHYTHM_MIN_POLY

    picks: dict[str, int] = {}
    if len(cands) == 1:
        r = cands[0]
        hint_lead, hint_rhythm = bool(_LEAD_NAME.search(_name(r))), bool(_RHYTHM_NAME.search(_name(r)))
        if is_rhythm_like(r) and not (hint_lead and not hint_rhythm):
            picks["rhythm"] = int(r.track_idx)
        elif is_lead_like(r) and not (hint_rhythm and not hint_lead):
            picks["lead"] = int(r.track_idx)
        return picks

    # Lead: a name hint wins; otherwise the most single-line track (most notes breaks ties).
    leads = [r for r in cands if _LEAD_NAME.search(_name(r)) and not _RHYTHM_NAME.search(_name(r))]
    pool = leads or [r for r in cands if is_lead_like(r)]
    lead = min(pool, key=lambda r: (r.mean_polyphony, -r.n_notes)) if pool else None
    if lead is not None:
        picks["lead"] = int(lead.track_idx)

    # Rhythm: a name hint wins; otherwise the most chordal remaining track.
    rest = [r for r in cands if lead is None or r.track_idx != lead.track_idx]
    rhythms = [r for r in rest if _RHYTHM_NAME.search(_name(r)) and not _LEAD_NAME.search(_name(r))]
    pool = rhythms or [r for r in rest if is_rhythm_like(r)]
    if pool:
        rhythm = max(pool, key=lambda r: (r.mean_polyphony, r.n_notes))
        picks["rhythm"] = int(rhythm.track_idx)
    return picks


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.parquet / "picks_guitar_v1.parquet"

    tracks = pd.read_parquet(a.parquet / "tracks.parquet")
    songs = pd.read_parquet(a.parquet / "songs.parquet")
    kept = set(songs.loc[songs.status == "kept", "song_id"])
    base = pd.read_parquet(a.parquet / "picks.parquet")
    used = base.groupby("song_id").track_idxs.apply(lambda s: {int(i) for v in s for i in v}).to_dict()

    rows = []
    n_songs = 0
    for sid, g in tracks[tracks.song_id.isin(kept)].groupby("song_id", sort=False):
        n_songs += 1
        for role, idx in pick_guitar_roles(g, used.get(sid, ())).items():
            rows.append({"song_id": sid, "role": role, "track_idxs": [idx], "source": SOURCE})
    guitar = pd.DataFrame(rows)
    pd.concat([base, guitar], ignore_index=True).to_parquet(out, index=False)

    by_role = guitar.groupby("role").song_id.nunique()
    both = guitar.groupby("song_id").role.nunique().eq(2).sum()
    print(f"songs scanned: {n_songs}")
    print(f"songs with rhythm guitar: {by_role.get('rhythm', 0)}, lead guitar: {by_role.get('lead', 0)}, both: {both}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
