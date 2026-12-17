from songgen.cover.riff_melody import riff_hook_phrases


def test_guitar_hook_reuses_contour_and_unwraps_vocal_octave_flicker():
    harmony = [{"root": 0, "intervals": (0, 4, 7)}] * 16
    lead = [(0, 60, 3), (4, 72, 2), (8, 64, 3), (12, 67, 3), (20, 62, 3)]
    returns = [
        {"bar": 3, "returns_to_bar": 1, "riff_attack_steps": [0, 4, 8], "transpose": 0},
        {"bar": 5, "returns_to_bar": 1, "riff_attack_steps": [0, 8], "variant": "instrumental"},
    ]
    first, repeat, bridge = riff_hook_phrases(lead, harmony, returns)
    assert first[0] == 1 and repeat[0] == 3 and bridge[:2] == (5, True)
    assert [pitch for _, _, pitch, _ in first[2]] == [pitch for _, _, pitch, _ in repeat[2]]
    assert len(first[2]) == 4
    assert min(note[2] for note in bridge[2]) > min(note[2] for note in first[2])
    assert bridge[2][-1][0] % 16 == 10
