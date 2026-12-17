import numpy as np

from songgen.cover.section_boundaries import bar_features, boundary_candidates, peaks, recurrence_features, refine_sections


def test_boundary_shift_moves_lift_and_keeps_sections_contiguous():
    sections = [{"first": 1, "last": 4, "mode": "verse"},
                {"first": 5, "last": 5, "mode": "lift"},
                {"first": 6, "last": 12, "mode": "chorus"},
                {"first": 13, "last": 15, "mode": "solo"}]
    confidence = np.zeros(15)
    confidence[7] = 0.9
    revised = refine_sections(sections, confidence, 0.6)
    assert [(item["first"], item["last"]) for item in revised] == [(1,6),(7,7),(8,12),(13,15)]
    assert sections[2]["first"] == 6
    assert peaks([0.9, 0.1, 0.8, 0.7, 0.1, 0.85], 0.5) == [2,5]
    assert bar_features([(1, 3, 60)], [(0, 16, (0, 4, 7))], 2).shape == (2,48)


def test_recurrence_can_keep_adjacent_candidates_and_is_key_invariant():
    features = bar_features([(0, 8, 60), (16, 24, 64)], [(0, 32, (0, 4, 7))], 2)
    transposed = bar_features([(0, 8, 63), (16, 24, 67)], [(0, 32, (3, 7, 10))], 2)
    np.testing.assert_allclose(recurrence_features(features), recurrence_features(transposed))
    assert boundary_candidates([0.8, 0.1, 0.8, 0.7], 0.6) == [2, 3]
