"""Fixed synthetic development controls for infer_chords (legacy vs bass_only vs bass_aware)."""

import unittest
import numpy as np

from songgen.cover.audio_analysis import Note, infer_chords
from songgen.cover.character import parse_chord


def _make_grid(bars, bpm=120.0):
    step = 60.0 / bpm
    return np.arange(bars * 4 + 1, dtype=float) * step


def _block(t0, t1, pitches, vel=85):
    return [Note(t0, t1, p, vel) for p in pitches]


class TestChordEstimationControls(unittest.TestCase):
    def test_ctrl1_normal_major_and_minor(self):
        # 4 bars (8 half-bar slots): C:M, C:M, A:m, A:m, F:M, F:M, G:M, G:M
        beats = _make_grid(4)
        other, bass = [], []
        prog = [(0, (60, 64, 67), 36), (9, (57, 60, 64), 45), (5, (53, 57, 60), 41), (7, (55, 59, 62), 43)]
        for bar, (_, triad, bp) in enumerate(prog):
            t0, t1 = bar * 2.0, (bar + 1) * 2.0
            other += _block(t0, t1, triad)
            bass += _block(t0, t1, [bp], vel=95)
        for mode in ("legacy", "bass_only", "bass_aware"):
            chords = infer_chords(other + bass if mode == "legacy" else other, beats, 4,
                                  bass_notes=None if mode == "legacy" else bass, mode=mode)
            expected_roots = [0, 0, 9, 9, 5, 5, 7, 7]
            got_roots = [parse_chord(c).root for c in chords]
            self.assertEqual(got_roots, expected_roots, f"mode={mode}: {chords}")
            self.assertIn("m", chords[2])  # A minor preserved

    def test_ctrl2_inversion_and_passing_bass_not_forced_as_root(self):
        # Bar 1: C/E (first inversion: E in bass, strong C-E-G triad in upper harmony)
        # Bar 2: C:M with a short passing B on last 0.25s of beat 4 -> Bar 3: A:m
        beats = _make_grid(3)
        other = (
            _block(0.0, 2.0, [60, 64, 67, 72], vel=95)
            + _block(2.0, 4.0, [60, 64, 67], vel=90)
            + _block(4.0, 6.0, [57, 60, 64], vel=90)
        )
        bass = (
            _block(0.0, 2.0, [40], vel=90)        # E2 inversion bass under C:M
            + _block(2.0, 3.75, [36], vel=90)     # C2
            + _block(3.75, 4.0, [35], vel=80)     # brief passing B1
            + _block(4.0, 6.0, [45], vel=90)      # A2
        )
        chords = infer_chords(other, beats, 3, bass_notes=bass, mode="bass_aware")
        roots = [parse_chord(c).root for c in chords]
        # Must keep C (0) during C/E inversion and passing-B bar, then move to A (9)
        self.assertEqual(roots, [0, 0, 0, 0, 9, 9], f"chords={chords}")

    def test_ctrl3_power_chord_true_sus4_and_G_with_low_D_in_guitar(self):
        # Bar 1: E:5 power chord (E in bass, E-B in guitar)
        # Bar 2: genuine D:sus4 (D in bass, D-G-A in guitar)
        # Bar 3: G:M with low D3 (50) in guitar (2nd inversion guitar) + G2 (43) in bass -> must predict G, not D:sus4!
        beats = _make_grid(3)
        other = (
            _block(0.0, 2.0, [52, 59, 64], vel=90)
            + _block(2.0, 4.0, [50, 55, 57, 62], vel=90)
            + _block(4.0, 6.0, [50, 55, 59, 62], vel=90)
        )
        bass = _block(0.0, 2.0, [40], vel=95) + _block(2.0, 4.0, [38], vel=95) + _block(4.0, 6.0, [43], vel=95)
        chords = infer_chords(other, beats, 3, bass_notes=bass, mode="bass_aware")
        roots = [parse_chord(c).root for c in chords]
        self.assertEqual(roots, [4, 4, 2, 2, 7, 7], f"chords={chords}")
        self.assertEqual(chords[2], "D:sus4")
        self.assertEqual(chords[4], "G:M")

    def test_ctrl4_silence_and_single_note_ambiguity_stay_N(self):
        # Bar 1: C:M, Bar 2: silence, Bar 3: single ambiguous note only, Bar 4: G:M
        beats = _make_grid(4)
        other = _block(0.0, 2.0, [60, 64, 67]) + _block(4.0, 6.0, [64]) + _block(6.0, 8.0, [55, 59, 62])
        bass = _block(0.0, 2.0, [36]) + _block(6.0, 8.0, [43])
        chords = infer_chords(other, beats, 4, bass_notes=bass, mode="bass_aware")
        self.assertEqual(chords[2:6], ["N", "N", "N", "N"], f"chords={chords}")
        self.assertEqual(parse_chord(chords[0]).root, 0)
        self.assertEqual(parse_chord(chords[6]).root, 7)

    def test_ctrl5_fast_halfbar_chord_changes_preserved(self):
        # Genuine fast half-bar alternation: D:M | G:M | D:M | G:M | A:M | D:M (with low D in guitar during G:M!)
        beats = _make_grid(3)
        slots_spec = [
            (2, [50, 54, 57, 62], 38),   # D:M
            (7, [50, 55, 59, 62], 43),   # G:M with low D in guitar
            (2, [50, 54, 57, 62], 38),   # D:M
            (7, [50, 55, 59, 62], 43),   # G:M
            (9, [52, 57, 61, 64], 45),   # A:M with low E in guitar
            (2, [50, 54, 57, 62], 38),   # D:M
        ]
        other, bass = [], []
        for idx, (_, triad, bp) in enumerate(slots_spec):
            t0, t1 = idx * 1.0, (idx + 1) * 1.0
            other += _block(t0, t1, triad, vel=90)
            bass += _block(t0, t1, [bp], vel=95)
        chords = infer_chords(other, beats, 3, bass_notes=bass, mode="bass_aware")
        got_roots = [parse_chord(c).root for c in chords]
        self.assertEqual(got_roots, [2, 7, 2, 7, 9, 2], f"chords={chords}")


if __name__ == "__main__":
    unittest.main()
