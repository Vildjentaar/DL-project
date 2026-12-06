"""Song filters (S1). Each filter returns a drop reason or None."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FilterParams:
    min_bars: int = 32
    max_bars: int = 300              # drops stray-event outliers (e.g. 5656 bars)
    max_tempo_spread: float = 0.05   # (max-min)/mean tempo
    min_grid_fit: float = 0.90
    min_active_tracks: int = 2


def drop_reason(song: dict, p: FilterParams) -> str | None:
    """First failing filter for a song row, in a fixed order."""
    if song.get("parse_error"):
        return "parse_error"
    if not song["is_4_4"]:
        return "not_4_4_or_ts_change"
    if song["tempo_spread"] > p.max_tempo_spread:
        return "unstable_tempo"
    if song["n_bars"] < p.min_bars:
        return "too_short"
    if song["n_bars"] > p.max_bars:
        return "too_long"
    if song["grid_fit"] < p.min_grid_fit:
        return "poor_grid_fit"
    if song["n_nonempty_tracks"] < p.min_active_tracks:
        return "too_few_tracks"
    return None
