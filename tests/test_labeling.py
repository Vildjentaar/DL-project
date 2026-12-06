import pytest

from songgen.labeling.cleaning import LabelingParams, quantize_levels, runs_from_levels
from songgen.labeling.labeling import label_curve, label_interval_levels

C, V, B, I, O = "chorus", "verse", "bridge", "intro", "outro"

REGRESSION = [
    ([3, 4, 2, 3, 5, 2, 4], [I, C, V, V, C, V, C]),
    ([3, 5, 2, 3, 5, 2, 4], [I, C, V, B, C, V, C]),
    ([4, 2, 3, 4, 2, 3, 4], [C, V, B, C, V, B, C]),
    ([2, 4, 5, 3, 2, 3], [I, V, C, V, V, C]),
]


@pytest.mark.parametrize("levels,expected", REGRESSION)
def test_design_regression_cases(levels, expected):
    # The design's 4.4 cases list *interval* levels (adjacent entries differ)
    # and mark non-end verses as verse, so the last verse-at-end rule is checked
    # via the expected lists above.
    assert label_interval_levels(levels) == expected


def expand(levels, bars=4):
    counts = []
    for lv in levels:
        counts += [lv] * bars
    return counts


@pytest.mark.parametrize("levels,expected", REGRESSION)
def test_full_pipeline_matches_regression(levels, expected):
    params = LabelingParams(K=max(levels), T=0.0)
    res = label_curve(expand(levels), params, song_id="x")
    assert [iv.label for iv in res.intervals] == expected


def test_labels_cover_every_bar_without_gaps():
    counts = [3, 3, 4, 4, 4, 2, 2, 2, 2, 5, 5, 5, 5, 1, 1, 1, 1, 4, 4, 4]
    res = label_curve(counts, LabelingParams(T=0.0), "s")
    assert res.intervals[0].start == 0
    assert res.intervals[-1].end == len(counts)
    for a, b in zip(res.intervals, res.intervals[1:]):
        assert a.end == b.start


def test_adjacent_intervals_differ_in_level():
    counts = [2, 5, 2, 5, 2, 5, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1]
    res = label_curve(counts, LabelingParams(T=1.0), "s", run_seed=3)
    for a, b in zip(res.intervals, res.intervals[1:]):
        assert a.level != b.level


def test_zero_temperature_is_deterministic():
    counts = [4, 4, 4, 4, 2, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5]
    a = label_curve(counts, LabelingParams(T=0.0), "s", run_seed=1)
    b = label_curve(counts, LabelingParams(T=0.0), "s", run_seed=999)
    assert a.cleaned_levels == b.cleaned_levels


def test_same_seed_same_labels_and_log():
    counts = [4, 4, 4, 4, 2, 2, 4, 4, 4, 4, 1, 1, 1, 1, 5, 5, 5, 5, 3, 5, 5, 5]
    a = label_curve(counts, LabelingParams(T=2.0), "song", run_seed=7)
    b = label_curve(counts, LabelingParams(T=2.0), "song", run_seed=7)
    assert a.cleaned_levels == b.cleaned_levels
    assert a.log.decisions == b.log.decisions


def test_hard_cap_survives_high_temperature():
    # a 4-bar dip exceeds max_dip_len=3 and must never be merged as a dip
    counts = [5] * 6 + [1] * 4 + [5] * 6
    for seed in range(20):
        res = label_curve(counts, LabelingParams(K=5, T=1000.0), "s", seed)
        assert len(res.intervals) == 3


def test_one_bar_spike_is_not_the_only_peak():
    counts = [3] * 8 + [5] + [3] * 8
    res = label_curve(counts, LabelingParams(K=5, T=0.0), "s")
    assert len(res.intervals) == 1


def test_quantize_and_runs():
    assert quantize_levels([0, 5, 10], 5) == [0, 3, 5]  # 2.5 rounds half up
    assert runs_from_levels([1, 1, 2, 2, 2, 1]) == [(0, 2, 1), (2, 5, 2), (5, 6, 1)]
    assert quantize_levels([0, 0], 5) == [0, 0]
