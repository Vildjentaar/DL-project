"""Per-bar element counting (design plan section 3.2). Pure functions.

A track is *active* in a bar if it has at least ``min_onsets`` note onsets
there. The count is the number of active tracks, drums included, over ALL
non-empty tracks in the file (not only the four picked roles).
"""

from __future__ import annotations

import numpy as np


def bar_edges(downbeats, end_time: float) -> np.ndarray:
    """Bar boundaries in seconds: downbeats plus the end of the piece."""
    downbeats = np.asarray(downbeats, dtype=float)
    if len(downbeats) == 0:
        return np.array([0.0, end_time])
    return np.append(downbeats, max(end_time, downbeats[-1]))


def onsets_per_bar(onsets, edges: np.ndarray) -> np.ndarray:
    """Number of onsets inside each bar [edges[i], edges[i+1])."""
    n_bars = len(edges) - 1
    if n_bars <= 0:
        return np.zeros(0, dtype=np.int32)
    idx = np.searchsorted(edges, np.asarray(onsets, dtype=float), side="right") - 1
    idx = idx[(idx >= 0) & (idx < n_bars)]
    return np.bincount(idx, minlength=n_bars).astype(np.int32)


def active_track_counts(per_track_onsets: list[np.ndarray], min_onsets: int = 2) -> np.ndarray:
    """Per-bar number of active tracks given each track's per-bar onset counts."""
    if not per_track_onsets:
        return np.zeros(0, dtype=np.int32)
    stacked = np.vstack(per_track_onsets)
    return (stacked >= min_onsets).sum(axis=0).astype(np.int32)
