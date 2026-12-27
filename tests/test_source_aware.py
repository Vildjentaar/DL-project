"""Unit tests for source-aware arrangement refinements (versions A, B, C, D)."""

import tempfile
import unittest
from pathlib import Path

from mido import MidiFile

from songgen.cover import band_cover
from songgen.cover import source_aware as sa
from songgen.cover.band_train import BandPlanner
from songgen.cover.character import SourceChord
from songgen.cover.pilot_data import read_parts
from songgen.cover.prototype import PROGRAMS, write_midi
from songgen.tokens.encode import Event


def _sample_roles():
    return {
        "lead": [Event(0, 0, 64, 4), Event(0, 8, 67, 4), Event(4, 0, 65, 4)],
        "bass": [Event(b, p, 40, 4) for b in range(8) for p in (0, 8)],
        "rhythm": [Event(b, p, 52 + t, 2) for b in range(8) for p in (0, 4, 8, 12) for t in (0, 7, 12)],
        "drums": [Event(b, p, 0 if p in (0, 8) else 1 if p in (4, 12) else 3, 0)
                  for b in range(8) for p in range(0, 16, 2)],
    }


class TestSourceAware(unittest.TestCase):
    def test_control_writer_byte_identical_to_prototype_writer(self):
        roles = _sample_roles()
        notes = sa.to_notes(roles)
        with tempfile.TemporaryDirectory() as tmp:
            p_legacy = Path(tmp) / "legacy.mid"
            p_new = Path(tmp) / "new.mid"
            write_midi(p_legacy, roles, 120, bars=8, programs=PROGRAMS)
            sa.write_notes_midi(p_new, notes, 120, bars=8, programs=PROGRAMS)
            self.assertEqual(p_legacy.read_bytes(), p_new.read_bytes())

    def test_lead_and_tempo_preserved_across_all_versions(self):
        roles = _sample_roles()
        a_notes = sa.to_notes(roles)
        chords = [SourceChord(root=(0 if s < 8 else 7), tones=(0, 4, 7), bass=(0 if s < 8 else 7), origin="estimated")
                  for s in range(16)]
        chords[3] = None  # low-confidence slot left to planner
        counts = [12, 12, 20, 22, 32, 34, 20, 10]
        levels, flat = sa.activity_levels(counts)
        self.assertFalse(flat)
        lead_bars = sa.lead_activity([(e.bar * 16 + e.pos, e.value, e.dur) for e in roles["lead"]], 8)
        versions, reports = sa.build_versions(a_notes, chords, levels, flat, lead_bars, "rock", 8)

        base_lead = sa.lead_signature(versions["A"])
        for v in ("B", "C", "D"):
            self.assertEqual(sa.lead_signature(versions[v]), base_lead)

        # Low-confidence slot kept untouched in B
        self.assertEqual(reports["B"]["slots_left_to_planner"], 1)
        self.assertEqual(reports["B"]["slots_edited"], 15)

        with tempfile.TemporaryDirectory() as tmp:
            tempos = {}
            for v, vnotes in versions.items():
                p = Path(tmp) / f"{v}.mid"
                sa.write_notes_midi(p, vnotes, 126, bars=8, programs=PROGRAMS)
                mid = MidiFile(p)
                tempos[v] = [(m.type, getattr(m, "tempo", None)) for m in mid.tracks[0]
                             if m.type in ("set_tempo", "time_signature")]
            for v in ("B", "C", "D"):
                self.assertEqual(tempos[v], tempos["A"])

    def test_power_chords_not_forced_into_triads_and_metal_keeps_power_core(self):
        roles = _sample_roles()
        a_notes = sa.to_notes(roles)
        power_and_major = [SourceChord(root=2, tones=(0, 7), bass=2, origin="estimated") if s % 2 == 0
                           else SourceChord(root=9, tones=(0, 3, 7), bass=9, origin="estimated")
                           for s in range(16)]
        b_rock, rep_rock = sa.apply_source_harmony(a_notes, power_and_major, "rock", 8)
        self.assertEqual(rep_rock["power_chord_slots_kept_as_power"], 8)
        slot0_pitches = {(n.pitch - 2) % 12 for n in b_rock if n.role == "rhythm" and 0 <= n.step < 8}
        self.assertNotIn(3, slot0_pitches)
        self.assertNotIn(4, slot0_pitches)

        b_metal, rep_metal = sa.apply_source_harmony(a_notes, power_and_major, "metal", 8)
        self.assertGreater(rep_metal.get("melodic_colour_answers", 0), 0)
        # Main chord attacks at step 8 (slot 1 start) remain power chord {0, 7}, while melodic answer at +6 carries minor 3rd
        main_attack_pcs = {(n.pitch - 9) % 12 for n in b_metal if n.role == "rhythm" and n.step == 8}
        self.assertEqual(main_attack_pcs, {0, 7})

    def test_flat_activity_not_artificially_thinned_and_velocities_structured(self):
        roles = _sample_roles()
        a_notes = sa.to_notes(roles)
        levels, flat = sa.activity_levels([20, 19, 20, 21, 20, 19, 20, 20])
        self.assertTrue(flat)
        c_notes, rep, tiers = sa.apply_source_activity(a_notes, levels, flat, [False] * 8, 8, "rock")
        self.assertEqual(set(tiers), {"mid"})
        self.assertEqual(rep.get("guitar_attacks_removed", 0), 0)
        self.assertEqual(rep.get("drum_hits_removed", 0), 0)
        g_vels = {n.vel for n in c_notes if n.role == "rhythm"}
        self.assertGreater(len(g_vels), 3)

    def test_band_cover_write_source_aware_mode_A_and_D_preserve_lead_and_tempo(self):
        roles = _sample_roles()
        model = BandPlanner(width=64, conditioned=True).eval()
        model.groove_thresholds = [0.4] * 5
        with tempfile.TemporaryDirectory() as tmp:
            src_mid = Path(tmp) / "src.mid"
            write_midi(src_mid, roles, 127, bars=8, programs=PROGRAMS)
            parts = read_parts(src_mid.read_bytes())
            lead_key = band_cover.select_lead_key(parts, None)
            notes = band_cover.monophonic(parts[lead_key])
            source = MidiFile(src_mid)
            out_a = Path(tmp) / "out_A.mid"
            out_d = Path(tmp) / "out_D.mid"
            meta_a = band_cover.write_source_aware_cover(
                out_a, model, source, parts, lead_key, notes, 8, 127, "rock", mode="A"
            )
            meta_d = band_cover.write_source_aware_cover(
                out_d, model, source, parts, lead_key, notes, 8, 127, "rock", mode="D"
            )
            self.assertEqual(meta_a["arrangement_mode"], "A")
            self.assertEqual(meta_d["arrangement_mode"], "D")
            self.assertEqual(meta_d["weights_loaded"], ["band_planner"])
            mid_a, mid_d = MidiFile(out_a), MidiFile(out_d)
            # Identical tempo & time signature map
            sig_a = [(m.type, getattr(m, "tempo", None), getattr(m, "numerator", None)) for m in mid_a.tracks[0]]
            sig_d = [(m.type, getattr(m, "tempo", None), getattr(m, "numerator", None)) for m in mid_d.tracks[0]]
            self.assertEqual(sig_a, sig_d)
            # Identical lead track messages (pitch, duration via delta times, velocity)
            lead_a = next(t for t in mid_a.tracks if t.name == "lead")
            lead_d = next(t for t in mid_d.tracks if t.name == "lead")
            self.assertEqual([(m.type, getattr(m, "note", None), getattr(m, "velocity", None), m.time) for m in lead_a],
                             [(m.type, getattr(m, "note", None), getattr(m, "velocity", None), m.time) for m in lead_d])
            # Mode D produces structured non-constant velocities on accompaniment
            rhythm_d = next(t for t in mid_d.tracks if t.name == "rhythm")
            vels_d = {m.velocity for m in rhythm_d if m.type == "note_on" and m.velocity}
            self.assertGreater(len(vels_d), 1)

    def test_full_song_silent_bars_transitions_and_solo_gap_without_cutting_lead(self):
        # 16-bar synthetic song: bar 1 silent, bars 2-5 sparse verse, bars 6-9 chorus, bars 10-13 silent-lead break, bars 14-16 chorus
        lead = ([Event(b, 0, 64, 4) for b in range(1, 9)] +
                [Event(b, 8, 67, 4) for b in range(1, 9)] +
                [Event(b, 0, 65, 4) for b in range(13, 16)])
        roles = {
            "lead": lead,
            "bass": [Event(b, p, 40, 4) for b in range(16) for p in (0, 8)],
            "rhythm": [Event(b, p, 52 + t, 2) for b in range(16) for p in (0, 4, 8, 12) for t in (0, 7, 12)],
            "drums": [Event(b, p, 0 if p in (0, 8) else 1 if p in (4, 12) else 3, 0)
                      for b in range(16) for p in range(0, 16, 2)],
        }
        a_notes = sa.to_notes(roles)
        chords = [SourceChord(root=4, tones=(0, 3, 7), bass=4, origin="estimated") for _ in range(32)]
        counts = [0, 12, 12, 12, 12, 40, 40, 40, 40, 36, 36, 36, 36, 40, 40, 40]
        levels, flat = sa.activity_levels(counts, full_song=True)
        self.assertFalse(flat)
        lead_notes = [(e.bar * 16 + e.pos, e.value, e.dur) for e in lead]
        lead_bars = sa.lead_activity(lead_notes, 16)
        solo_win = sa.find_solo_window(lead_notes, counts, 16, solo_bars=4)
        self.assertEqual(solo_win, (10, 14))  # 1-based bars 10..13 (exact silent-lead break)
        solo_notes = sa.build_solo_notes(lead_notes, chords, solo_win[0], solo_bars=4)
        self.assertGreater(len(solo_notes), 8)
        versions, reports = sa.build_versions(
            a_notes, chords, levels, flat, lead_bars, "metal", 16,
            full_song=True, counts=counts, rests={0, 1}, solo_notes=solo_notes, solo_window=solo_win,
        )
        d_notes = versions["D"]
        # Bar 1 (rests {0, 1}) stays completely silent for accompaniment
        self.assertEqual([n for n in d_notes if n.role != "lead" and n.bar == 0], [])
        # Lead untouched
        self.assertEqual(sa.lead_signature(d_notes), sa.lead_signature(a_notes))
        # Solo stays strictly within bars 10..13 (0-based 9..12), zero overlap with lead bars
        solo_bars_used = {n.bar for n in d_notes if n.role == "guitar_feature"}
        lead_bars_used = {n.bar for n in d_notes if n.role == "lead"}
        self.assertEqual(solo_bars_used & lead_bars_used, set())
        # Chorus (bars 6..9 -> 0-based 5..8) has more drum hits than sparse verse (bars 2..5 -> 0-based 1..4)
        verse_drums = sum(1 for n in d_notes if n.role == "drums" and 1 <= n.bar <= 4)
        chorus_drums = sum(1 for n in d_notes if n.role == "drums" and 5 <= n.bar <= 8)
        self.assertGreater(chorus_drums, verse_drums)


if __name__ == "__main__":
    unittest.main()
