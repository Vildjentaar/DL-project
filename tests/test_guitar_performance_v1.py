"""Unit tests for polyphonic string/fret placement, pick/mute planning (tab_pick_v1),
unplayable-chord fallback, and separate riff phrase-ending candidate (phrase_answer_v1)."""

from __future__ import annotations

from songgen.cover.cohesive_band import ArticulatedNote
from songgen.cover.guitar_performance_v1 import (
    apply_rhythm_guitar_performance_v1,
    plan_polyphonic_string_frets,
)


def test_polyphonic_power_chords_distinct_strings_reachable_and_fallback():
    # Standard rock power chords E5, G5, A5, D5 + ONE impossible chord (pitch 34 below low E2!)
    clusters = [
        (0, (40, 47, 52)),   # E5 -> 6:0, 5:2, 4:2
        (4, (43, 50, 55)),   # G5 -> 6:3, 5:5, 4:5
        (8, (45, 52, 57)),   # A5 -> 5:0/6:5
        (12, (50, 57, 62)),  # D5 -> 5:5, 4:7, 3:7 or 4:0, 3:2, 2:3
        (16, (34, 41, 46)),  # Unplayable (Bb1=34 < low E2=40) -> MUST fallback cleanly!
    ]
    grips, stats = plan_polyphonic_string_frets(clusters)
    assert stats["total_chords"] == 5
    assert stats["playable_chords"] == 4
    assert stats["unplayable_chords_fallback"] == 1
    assert stats["string_collisions"] == 0
    assert stats["max_fret_span"] <= 4
    assert grips[4] is None
    for g in grips[:4]:
        assert g is not None
        assert len({s for s, _ in g}) == len(g)


def test_tab_pick_v1_preserves_pitches_onsets_non_rhythm_and_applies_upstroke_and_choke():
    notes = [
        # Non-rhythm tracks must remain 100% untouched
        ArticulatedNote("lead", 0, 72, 4, 100, "normal", 0.95, 0),
        ArticulatedNote("bass", 0, 28, 4, 96, "open", 0.92, 0),
        ArticulatedNote("drums", 0, 36, 1, 108, "normal", 0.50, 0),
        # Bar 1: open E5 (step 0, dur 4) -> fast palm-muted E5 chugs at steps 4 (down), 6 (up), 8 (down), 10 (up)
        ArticulatedNote("rhythm", 0, 40, 4, 102, "open", 0.90, 0),
        ArticulatedNote("rhythm", 0, 47, 4, 100, "open", 0.90, 4),
        ArticulatedNote("rhythm", 0, 52, 4, 98, "open", 0.90, 8),
        ArticulatedNote("rhythm", 4, 40, 2, 82, "mute", 0.44, 0),
        ArticulatedNote("rhythm", 4, 47, 2, 70, "mute", 0.44, 2),
        ArticulatedNote("rhythm", 6, 40, 2, 82, "mute", 0.44, 0),
        ArticulatedNote("rhythm", 6, 47, 2, 70, "mute", 0.44, 2),
        ArticulatedNote("rhythm", 8, 40, 2, 84, "mute", 0.44, 0),
        ArticulatedNote("rhythm", 8, 47, 2, 72, "mute", 0.44, 2),
        ArticulatedNote("rhythm", 10, 40, 2, 82, "mute", 0.44, 0),
        ArticulatedNote("rhythm", 10, 47, 2, 70, "mute", 0.44, 2),
        # Unplayable chord at step 12 must fall back verbatim
        ArticulatedNote("rhythm", 12, 34, 4, 90, "open", 0.88, 3),
        ArticulatedNote("rhythm", 12, 41, 4, 88, "open", 0.88, 7),
    ]
    out, rep = apply_rhythm_guitar_performance_v1(notes, tiers=["high"], tempo=120, bars=1)

    # Non-rhythm 100% identical
    assert out[:3] == notes[:3]
    # Exact same pitches and primary steps for all rhythm notes
    assert [(n.step, n.pitch) for n in out if n.role == "rhythm"] == [(n.step, n.pitch) for n in notes if n.role == "rhythm"]
    # Unplayable chord at step 12 untouched
    assert out[-2:] == notes[-2:]
    assert rep["fretboard"]["unplayable_chords_fallback"] == 1
    assert rep["fretboard"]["string_collisions"] == 0
    # Open (step 0) -> mute (step 4) explicit string-stop reduced gate
    assert rep["open_to_mute_choke_count"] == 1
    assert out[3].gate < notes[3].gate
    # Step 6 & step 10 are alternate-picked upstrokes: higher pitch (47) starts BEFORE lower pitch (40)!
    assert rep["pick_counts"]["upstroke"] == 2
    s6_low, s6_hi = out[8], out[9]
    assert s6_low.pitch == 40 and s6_hi.pitch == 47
    assert s6_hi.tick_offset < s6_low.tick_offset, "Upstroke must strike higher string before lower string"
    assert rep["down_minus_up_vel"] > 0
