"""Regression tests for audio beat-grid cleaning, MIDI beat guide bounds, pickups, and tempo changes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from songgen.cover.audio_analysis import (
    AUDIO_RATE,
    active_audio_bounds,
    clean_beat_sequence,
    midi_beat_guide,
)


class TestAudioTiming(unittest.TestCase):
    def test_removes_isolated_spurious_split_beat(self):
        # 105 BPM (~0.571s/beat) with one spurious half-beat inserted between beat 11 and 12 (Tubthumping pattern)
        true_beats = np.arange(24) * 0.575 + 2.30
        corrupted = np.insert(true_beats, 12, 0.5 * (true_beats[11] + true_beats[12]))
        cleaned, repairs = clean_beat_sequence(corrupted)
        self.assertEqual(len(cleaned), len(true_beats))
        self.assertTrue(np.allclose(cleaned, true_beats, atol=1e-6))
        self.assertEqual([r["kind"] for r in repairs], ["removed_split_beat"])

    def test_smooths_syncopation_snap_without_altering_rest_of_grid(self):
        # 120 BPM (0.50s/beat) with two intermediate beats snapped early by 0.26s (Knock bar 60 pattern)
        true_beats = np.arange(24) * 0.50 + 112.38
        corrupted = true_beats.copy()
        corrupted[12] -= 0.26  # 118.38 -> 118.12 (0.24s IBI = 250 BPM)
        corrupted[13] -= 0.26  # 118.88 -> 118.62 (then 0.76s IBI = 78.9 BPM)
        cleaned, repairs = clean_beat_sequence(corrupted)
        self.assertEqual(len(cleaned), len(true_beats))
        self.assertTrue(np.allclose(cleaned, true_beats, atol=1e-3))
        self.assertEqual([r["kind"] for r in repairs], ["smoothed_syncopation_jitter"])

    def test_inserts_isolated_missed_beat(self):
        true_beats = np.arange(20) * 0.50 + 1.0
        corrupted = np.delete(true_beats, 10)
        cleaned, repairs = clean_beat_sequence(corrupted)
        self.assertEqual(len(cleaned), len(true_beats))
        self.assertTrue(np.allclose(cleaned, true_beats, atol=1e-6))
        self.assertEqual([r["kind"] for r in repairs], ["inserted_missed_beat"])

    def test_preserves_genuine_step_tempo_change_and_double_time(self):
        # Genuine step change: 16 beats at 100 BPM (0.60s) -> 16 beats at 140 BPM (0.4286s)
        ibis_step = [0.60] * 16 + [60.0 / 140.0] * 16
        beats_step = np.r_[0.0, np.cumsum(ibis_step)]
        cleaned_step, repairs_step = clean_beat_sequence(beats_step)
        self.assertEqual(repairs_step, [])
        self.assertTrue(np.allclose(cleaned_step, beats_step, atol=1e-6))

        # Genuine sustained double-time: 16 beats at 80 BPM (0.75s) -> 16 beats at 160 BPM (0.375s)
        ibis_dt = [0.75] * 16 + [0.375] * 16
        beats_dt = np.r_[0.0, np.cumsum(ibis_dt)]
        cleaned_dt, repairs_dt = clean_beat_sequence(beats_dt)
        self.assertEqual(repairs_dt, [])
        self.assertTrue(np.allclose(cleaned_dt, beats_dt, atol=1e-6))

        # Genuine gradual accelerando: 100 BPM -> 132 BPM over 32 beats
        ibis_acc = np.linspace(0.60, 60.0 / 132.0, 32)
        beats_acc = np.r_[0.0, np.cumsum(ibis_acc)]
        cleaned_acc, repairs_acc = clean_beat_sequence(beats_acc)
        self.assertEqual(repairs_acc, [])
        self.assertTrue(np.allclose(cleaned_acc, beats_acc, atol=1e-6))

    def test_midi_beat_guide_ignores_trailing_meta_padding_and_preserves_tempo_change(self):
        # Synthetic 8-bar MIDI: bars 1-4 at 100 BPM, bars 5-8 at 130 BPM, plus 1.5 empty trailing bars before end_of_track
        mid = MidiFile(ticks_per_beat=480)
        cond = MidiTrack()
        cond.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        cond.append(MetaMessage("set_tempo", tempo=bpm2tempo(100), time=0))
        cond.append(MetaMessage("set_tempo", tempo=bpm2tempo(130), time=4 * 4 * 480))
        cond.append(MetaMessage("end_of_track", time=int(5.5 * 4 * 480)))  # total = 9.5 bars meta
        mid.tracks.append(cond)
        notes = MidiTrack()
        # Notes spanning bars 1..8 (ending at 7.9 bars = 8 bars musical extent)
        notes.append(Message("note_on", note=60, velocity=90, time=0))
        notes.append(Message("note_off", note=60, velocity=0, time=int(7.9 * 4 * 480)))
        notes.append(MetaMessage("end_of_track", time=int(1.6 * 4 * 480)))
        mid.tracks.append(notes)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tempo_change.mid"
            mid.save(p)
            beats, tracker, _ = midi_beat_guide(p)
        self.assertEqual(tracker, "MIDI beat guide")
        self.assertEqual((len(beats) - 1) // 4, 8)  # exactly 8 bars, NOT 10
        ibis = np.diff(beats)
        # First 4 bars (16 beats) at 100 BPM (0.60s), last 4 bars (16 beats) at 130 BPM (~0.4615s)
        self.assertTrue(np.allclose(ibis[:16], 0.60, atol=1e-3))
        self.assertTrue(np.allclose(ibis[16:], 60.0 / 130.0, atol=1e-3))

    def test_active_audio_bounds_distinguishes_pickup_from_leading_silence(self):
        sr = AUDIO_RATE
        # 4 seconds stereo: silence 0..0.10s, real pickup 0.10..0.38s, main body 0.38..3.0s, silence 3.0..4.0s
        x = np.zeros((4 * sr, 2), dtype=np.float32)
        t = np.arange(4 * sr) / sr
        tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
        x[int(0.10 * sr):int(0.38 * sr)] = (0.15 * tone[int(0.10 * sr):int(0.38 * sr)])[:, None]
        x[int(0.38 * sr):int(3.00 * sr)] = (0.30 * tone[int(0.38 * sr):int(3.00 * sr)])[:, None]
        first_a, last_a = active_audio_bounds(x, sr)
        self.assertLess(first_a, 0.38 - 0.08)  # detects pickup before 0.38s downbeat
        self.assertLess(last_a, 3.15)          # excludes 1.0s trailing silence

        # Pure leading silence before 0.38s downbeat (no pickup)
        x2 = x.copy()
        x2[:int(0.38 * sr)] = 0.0
        first_b, _ = active_audio_bounds(x2, sr)
        self.assertGreaterEqual(first_b, 0.38 - 0.08)


if __name__ == "__main__":
    unittest.main()
