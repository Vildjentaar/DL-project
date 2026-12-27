"""Unit tests for Mode E cohesive riff cells, bass/drum lock, crash cleanup, and phrased solo."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from mido import MidiFile

from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.character import parse_chord


class TestCohesiveBandModeE(unittest.TestCase):
    def _synthetic_song(self, bars: int = 16):
        # 4 bars low verse -> 8 bars high chorus -> 4 bars solo gap
        counts = np.array([8, 9, 8, 10, 32, 34, 33, 35, 32, 34, 33, 35, 22, 22, 22, 22], dtype=float)[:bars]
        levels, flat = sa.activity_levels(counts, full_song=True)
        lead_notes = []
        for b in range(min(bars, 12)):
            for off, p in ((0, 62), (3, 64), (6, 66)):
                lead_notes.append((b * 16 + off, p, 2))
        lead_bars = sa.lead_activity(lead_notes, bars)
        # Alternating D major -> G major every half-bar in chorus
        chords = []
        for slot in range(bars * 2):
            if slot % 2 == 0:
                chords.append(parse_chord("D:M"))
            else:
                chords.append(parse_chord("G:M"))
        # Baseline A notes with 4-bar automatic crashes and random 16th clutter
        a_notes = [sa.Note("lead", pos, p, d) for pos, p, d in lead_notes]
        for slot in range(bars * 2):
            st = slot * 8
            for off in (0, 1, 2, 3, 4, 6, 7):
                a_notes.append(sa.Note("rhythm", st + off, 50, 1))
            for off in (0, 2, 4, 6):
                a_notes.append(sa.Note("bass", st + off, 38, 2))
            a_notes.append(sa.Note("drums", st, sa.KICK, 0))
            a_notes.append(sa.Note("drums", st + 4, sa.SNARE, 0))
            if slot % 8 == 0:
                a_notes.append(sa.Note("drums", st, sa.CRASH, 0))
        return a_notes, chords, levels, flat, lead_bars, lead_notes, counts

    def test_eliminates_16th_wall_and_4bar_crash_spam_while_locking_bass_and_kick(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts = self._synthetic_song(16)
        notes, rep = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 16,
            full_song=True, counts=counts,
        )
        # No bar in Mode E should have >= 10 distinct guitar attack steps (eliminates 16th-note machine-gun walls)
        for b in range(16):
            g_steps = {n.pos for n in notes if n.role == "rhythm" and n.bar == b}
            self.assertLessEqual(len(g_steps), 8, f"Bar {b+1} too dense: {sorted(g_steps)}")
        # Every open/sustain guitar chord should have a locked bass note or chord-change anchor
        open_g_steps = {n.step for n in notes if n.role == "rhythm" and n.kind in ("open", "sustain")}
        bass_steps = {n.step for n in notes if n.role == "bass"}
        self.assertTrue(open_g_steps.issubset(bass_steps), "Bass must lock to every open/sustain guitar riff accent")
        # Both mute and open/sustain articulations exist
        kinds = {n.kind for n in notes if n.role == "rhythm"}
        self.assertTrue({"mute", "open", "sustain"}.issubset(kinds))

    def test_riff_core_preserved_and_phrase_tail_varied(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts = self._synthetic_song(16)
        notes, _ = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 16,
            full_song=True, counts=counts,
        )
        # Chorus bars 4..11 (0-based): Bar 4 and Bar 6 share identical first-half core steps (0..7)
        b4_first = {n.pos for n in notes if n.role == "rhythm" and n.bar == 4 and n.pos < 8}
        b6_first = {n.pos for n in notes if n.role == "rhythm" and n.bar == 6 and n.pos < 8}
        self.assertEqual(b4_first, b6_first)
        # Bar 4 (odd) and Bar 7 (4th-bar turnaround) differ in second-half phrasing
        b4_tail = sorted({(n.pos, n.dur) for n in notes if n.role == "rhythm" and n.bar == 4 and n.pos >= 8})
        b7_tail = sorted({(n.pos, n.dur) for n in notes if n.role == "rhythm" and n.bar == 7 and n.pos >= 8})
        self.assertNotEqual(b4_tail, b7_tail)

    def test_phrased_solo_has_call_response_breaths_ascending_climb_and_reset_pitchwheel(self):
        a_notes, chords, levels, flat, lead_bars, lead_notes, counts = self._synthetic_song(16)
        solo_notes, curves = cb.build_phrased_solo(lead_notes, chords, first_bar_one_based=13, solo_bars=4)
        # Fewer, singing notes (10..15 notes across 4 bars), zero 8-note C-B-C-B oscillation
        self.assertGreaterEqual(len(solo_notes), 10)
        self.assertLessEqual(len(solo_notes), 15)
        bar3_pitches = [n.pitch for n in solo_notes if n.bar == 14]
        self.assertEqual(bar3_pitches, sorted(bar3_pitches), "Bar 3 climb must not oscillate down-up-down-up")
        # Natural breaths at end of Bar 1 (steps 13..15 empty) and Bar 4 Beat 4 (steps 12..15 empty for band pickup)
        bar1_occupied = {s for n in solo_notes if n.bar == 12 for s in range(n.pos, n.pos + n.dur)}
        self.assertFalse(bar1_occupied & {14, 15})
        bar4_occupied = {s for n in solo_notes if n.bar == 15 for s in range(n.pos, n.pos + n.dur)}
        self.assertFalse(bar4_occupied & {12, 13, 14, 15})
        # Write MIDI and verify pitchwheel events exist and end cleanly at 0
        notes, _ = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, lead_notes, "metal", 16,
            full_song=True, counts=counts, solo_notes=solo_notes, solo_window=(13, 17),
        )
        with tempfile.TemporaryDirectory() as tmp:
            mid_p = Path(tmp) / "test_e.mid"
            cb.write_articulated_notes_midi(mid_p, notes, 120, bars=16, pitch_curves=curves)
            mf = MidiFile(mid_p)
            gf = next(t for t in mf.tracks if t.name == "guitar_feature")
            pws = [m.pitch for m in gf if m.type == "pitchwheel"]
            self.assertGreater(len(pws), 20)
            self.assertEqual(pws[-1], 0)


if __name__ == "__main__":
    unittest.main()
