import numpy as np

from songgen.cover.harmonic_motif import conditioned_features


def test_chord_features_transpose_with_motif_and_preserve_relative_timing():
    seed = [60, 64, 67, 65]
    original = conditioned_features(seed, seed, 0, 16, 12, [0, 4, 7])
    shifted = [note+2 for note in seed]
    transposed = conditioned_features(shifted, shifted, 0, 16, 12, [2, 6, 9])
    assert original.shape == (23,)
    np.testing.assert_array_equal(original, transposed)
    assert set(np.flatnonzero(original[11:])) == {7, 11, 2}
