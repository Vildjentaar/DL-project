import numpy as np

from songgen.data.counts import active_track_counts, bar_edges, onsets_per_bar


def test_onsets_per_bar():
    edges = bar_edges([0.0, 2.0, 4.0], 6.0)
    assert list(edges) == [0.0, 2.0, 4.0, 6.0]
    got = onsets_per_bar([0.0, 0.5, 1.9, 2.0, 5.9, 6.0, 7.0], edges)
    assert list(got) == [3, 1, 1]  # onsets at/after the end are ignored


def test_active_track_counts_threshold():
    a = np.array([4, 0, 2])
    b = np.array([1, 3, 2])
    assert list(active_track_counts([a, b], min_onsets=2)) == [1, 1, 2]
    assert list(active_track_counts([], 2)) == []
