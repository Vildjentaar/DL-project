"""Unit tests for Mode E2 multi-cue sectioning, 6-cell riff vocabulary, lead-aware shortening,
RiffCellSelector inference, and melodic_v2 solo + 2-bar short-gap answer fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from mido import MidiFile

from songgen.cover import cohesive_band as cb
from songgen.cover import cohesive_v2 as cv2
from songgen.cover import source_aware as sa
from songgen.cover.character import parse_chord


class TestCohesiveV2(unittest.TestCase):
    def _narrow_band_song(self, bars: int = 24):
        # Narrow accompaniment counts (16-20) like Heart, but Bars 8..15 have richer polyphony + higher lead + repeating chords
        counts = np.array([16, 17, 16, 17, 16, 17, 16, 17, 19, 20, 19, 20, 19, 20, 19, 20, 16, 17, 16, 17, 16, 17, 16, 17], dtype=float)[:bars]
        levels, flat = sa.activity_levels(counts, full_song=True)
        lead_notes = []
        window_parts = {(1, 0, 30, "guitar"): []}
        for b in range(bars):
            is_chorus = 8 <= b < 16
            if b not in (20, 21):  # 2-bar vocal gap at Bars 21-22 (0-based 20-21)
                for off in ((0, 2, 4, 8, 10, 12) if is_chorus else (0, 6)):
                    lead_notes.append((b * 16 + off, 72 if is_chorus else 64, 2))
            for step in range(0, 16, 2 if is_chorus else 4):
                window_parts[(1, 0, 30, "guitar")].append((b * 16 + step, 45, 2))
                if is_chorus:
                    window_parts[(1, 0, 30, "guitar")].append((b * 16 + step, 52, 2))
        lead_bars = sa.lead_activity(lead_notes, bars)
        chords = [parse_chord("D:M" if (s // 2) % 2 == 0 else "G:M") for s in range(bars * 2)]
        a_notes = [sa.Note("lead", pos, p, d) for pos, p, d in lead_notes]
        for s in range(bars * 2):
            for off in (0, 2, 4, 6):
                a_notes.append(sa.Note("rhythm", s * 8 + off, 50, 2))
                a_notes.append(sa.Note("bass", s * 8 + off, 38, 2))
            a_notes.append(sa.Note("drums", s * 8, sa.KICK, 0))
            a_notes.append(sa.Note("drums", s * 8 + 4, sa.SNARE, 0))
        return a_notes, chords, levels, flat, lead_bars, lead_notes, counts, window_parts

    def test_multicue_breaks_narrow_band_flatness_and_shortens_guitar_when_lead_busy(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts, wparts = self._narrow_band_song(24)
        notes, rep = cv2.build_cohesive_mode_e2(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 24,
            full_song=True, counts=counts, window_parts=wparts, lead_key=(0, 2, 80, "lead"),
        )
        self.assertTrue(rep["multicue_section_info"]["used_multicue"])
        tiers_seen = {s["tier"] for s in rep["sections"]}
        self.assertIn("high", tiers_seen)
        self.assertGreaterEqual(len(tiers_seen), 2)
        # Rhythm guitar stays in warm playable register (all roots/octaves <= 64)
        g_pitches = [n.pitch for n in notes if n.role == "rhythm"]
        self.assertTrue(all(40 <= p <= 64 for p in g_pitches))

    def test_learned_riff_selector_runs_cleanly_in_mode_e2(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts, wparts = self._narrow_band_song(24)
        torch.manual_seed(0)
        sel = cv2.RiffCellSelector(in_dim=16, hidden=32).eval()
        notes_b, rep_b = cv2.build_cohesive_mode_e2(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 24,
            full_song=True, counts=counts, window_parts=wparts, lead_key=(0, 2, 80, "lead"),
            riff_selector=sel, selector_scope="all",
        )
        notes_a, _ = cv2.build_cohesive_mode_e2(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 24,
            full_song=True, counts=counts, window_parts=wparts, lead_key=(0, 2, 80, "lead"),
            riff_selector=None,
        )
        notes_c, rep_c = cv2.build_cohesive_mode_e2(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 24,
            full_song=True, counts=counts, window_parts=wparts, lead_key=(0, 2, 80, "lead"),
            riff_selector=sel, selector_scope="phrase_endings",
        )
        self.assertTrue(rep_b["riff_selector_used"])
        self.assertEqual(rep_c["riff_selector_scope"], "phrase_endings")
        self.assertGreater(len(rep_c["selector_interventions"]), 0)
        # Variant C must preserve identical first-half (steps 0..7) rhythm core to Variant A on every bar!
        for b in range(24):
            a_core = {(n.pos, n.pitch) for n in notes_a if n.role == "rhythm" and n.bar == b and n.pos < 8}
            c_core = {(n.pos, n.pitch) for n in notes_c if n.role == "rhythm" and n.bar == b and n.pos < 8}
            self.assertEqual(a_core, c_core, f"Variant C altered strong-beat riff core in bar {b+1}")

    def test_melodic_v2_solo_and_short_2bar_answer_fallback(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts, _ = self._narrow_band_song(24)
        # No 4-bar silent gap exists, so short 2-bar answer window (Bars 21-22) should be found!
        self.assertIsNone(sa.find_solo_window(lead_notes, counts, 24, solo_bars=4))
        short_win = cv2.find_short_guitar_answer_window(lead_notes, counts, 24, answer_bars=2)
        self.assertEqual(short_win, (21, 23))
        ans_notes, curves = cv2.build_melodic_solo_v2(lead_notes, chords, short_win[0], solo_bars=2)
        self.assertGreaterEqual(len(ans_notes), 4)
        self.assertLessEqual(len(ans_notes), 8)
        # Verify pitchwheel resets cleanly to 0 in written MIDI
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ans.mid"
            cb.write_articulated_notes_midi(p, ans_notes, 120, bars=24, pitch_curves=curves)
            gf = next(t for t in MidiFile(p).tracks if t.name == "guitar_feature")
            pws = [m.pitch for m in gf if m.type == "pitchwheel"]
            self.assertGreater(len(pws), 10)
            self.assertEqual(pws[-1], 0)


if __name__ == "__main__":
    unittest.main()
