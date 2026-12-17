import numpy as np

from songgen.cover.solo import mark_solo, solo_line, solo_track, solo_window


def test_prefers_between_choruses_and_keeps_section_coverage():
    sections = [
        {"mode": "intro", "first": 1, "last": 4},
        {"mode": "chorus", "first": 5, "last": 8},
        {"mode": "bridge", "first": 9, "last": 13},
        {"mode": "final", "first": 14, "last": 17},
    ]
    rate, ticks = 1000, 10
    audio = np.zeros((17*rate, 2))
    audio[4*rate:8*rate] = 0.1
    audio[13*rate:] = 0.1
    time = np.arange(17*4*ticks+1)/(4*ticks)
    (first, end), placement = solo_window(audio, sections, time, rate, ticks)
    assert (first, end, placement) == (9, 13, "between_choruses")
    new = mark_solo(sections, first, end)
    assert [(s["first"], s["last"]) for s in new] == [(1,4),(5,8),(9,12),(13,13),(14,17)]
    assert solo_window(np.full_like(audio, 0.1), sections, time, rate, ticks)[1] == "opening_extension"


def test_guitar_line_uses_theme_and_lands_in_harmony():
    sections = [{"mode": "chorus", "first": 1, "last": 4}]
    source = [(0, 60, 4), (4, 64, 4), (8, 67, 4), (12, 64, 4)]
    chords = [{"root": 0, "intervals": [0,4,7]}]*8
    notes = solo_line(source, sections, chords, 1, 5, None)
    assert [pitch % 12 for _,pitch in notes[:4]] == [0,4,7,4]
    assert notes[-1][1]%12 in {0,4,7}
    assert all(52 <= pitch <= 75 for _,pitch in notes)
    assert notes[-1][1] > max(pitch for _,pitch in notes[:4])
    assert sum(32 <= onset < 48 for onset,_ in notes) >= 6
    track = solo_track(notes, 5, 480, 4*4*480)
    assert track.name == "guitar_feature"
    assert any(event.type == "pitchwheel" and event.pitch < -7000 for event in track)
