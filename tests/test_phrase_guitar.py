import numpy as np
import torch

from songgen.cover.phrase_guitar import section_guitars


def test_four_bar_guitar_sections_keep_rests_and_sustain_chords():
    def predict(x):
        return torch.full((len(x), 32, 3), 1.7)

    profile = np.ones((16, 1))
    repeats = [{"bar": 5, "returns_to_bar": 1}]
    sections = section_guitars((predict, None), profile, {9}, repeats, [], range(0, 128, 4))
    assert [bar for bar, _ in sections] == [1]
    _, notes = sections[0]
    assert notes[0][0] == 0 and notes[-1][0] >= 48
    assert all(start < end <= 64 for start, end, _ in notes)
    assert any(end-start >= 3 and chord for start, end, chord in notes)
