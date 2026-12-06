import numpy as np
import pytest

from songgen.data.chunks import (
    bucketize, chunk_sizes, density_edges, make_chunks, tempo_bucket,
)
from songgen.data.drums import CLASS_INDEX, DRUM_CLASSES, class_to_gm, gm_to_class
from songgen.data.keynorm import MAJOR, MINOR, estimate_key, transpose_shift
from songgen.data.splits import artist_of, assign_split, split_of_song


# ---- key normalization ----
@pytest.mark.parametrize("tonic", range(12))
def test_estimate_key_recovers_major_and_minor(tonic):
    assert estimate_key(np.roll(MAJOR, tonic))[:2] == (tonic, "major")
    assert estimate_key(np.roll(MINOR, tonic))[:2] == (tonic, "minor")


@pytest.mark.parametrize("tonic", range(12))
def test_transposition_lands_on_c_major_and_a_minor(tonic):
    s = transpose_shift(tonic, "major")
    assert -6 <= s <= 5 and (tonic + s) % 12 == 0
    s = transpose_shift(tonic, "minor")
    assert -6 <= s <= 5 and (tonic + s) % 12 == 9


def test_empty_histogram_is_safe():
    assert estimate_key(np.zeros(12)) == (0, "major", 0.0)


# ---- drums ----
def test_drum_mapping_covers_all_notes_with_12_classes():
    assert len(DRUM_CLASSES) == 12
    for n in range(128):
        assert 0 <= gm_to_class(n) < 12
    assert gm_to_class(36) == CLASS_INDEX["kick"]
    assert gm_to_class(75) == CLASS_INDEX["other_perc"]


def test_representative_notes_round_trip():
    for i in range(12):
        if DRUM_CLASSES[i] == "other_perc":
            continue
        assert gm_to_class(class_to_gm(i)) == i


# ---- chunking ----
def test_chunk_sizes_examples():
    assert chunk_sizes(12) == [8, 4]
    assert chunk_sizes(8) == [8]
    assert chunk_sizes(4) == [4]
    assert chunk_sizes(17) == [8, 5, 4]
    assert chunk_sizes(16) == [8, 8]


def test_chunk_invariants_no_gaps_overlaps_or_oversize():
    for length in range(4, 80):
        sizes = chunk_sizes(length)
        assert sum(sizes) == length
        assert max(sizes) <= 8 and min(sizes) >= 4


def test_make_chunks_contiguous_and_first_flag():
    ivs = [(0, 12, "intro", 0.4), (12, 20, "chorus", 1.0)]
    cs = make_chunks("a/b.mid", ivs)
    assert [(c.start_bar, c.end_bar, c.first) for c in cs] == [
        (0, 8, True), (8, 12, False), (12, 20, True)]
    for a, b in zip(cs, cs[1:]):
        assert a.end_bar == b.start_bar


def test_buckets():
    assert [tempo_bucket(b) for b in (60, 80, 99, 100, 130, 200)] == [0, 1, 1, 2, 3, 4]
    edges = density_edges(range(100))
    assert len(edges) == 4
    assert bucketize(0, edges) == 0 and bucketize(99, edges) == 4


# ---- splits ----
def test_split_deterministic_and_artist_grouped():
    assert split_of_song("Queen/a.mid") == split_of_song("Queen/b.1.mid")
    assert assign_split("Queen") == assign_split("queen ")
    assert artist_of("AC_DC/x.mid") == "ac_dc"


def test_split_proportions():
    splits = [assign_split(f"artist{i}") for i in range(5000)]
    assert 0.87 < splits.count("train") / 5000 < 0.93
    assert 0.03 < splits.count("val") / 5000 < 0.07
    assert 0.03 < splits.count("test") / 5000 < 0.07
