"""Tests for opt-in V4 + V7 silent-bar reranker CLI/API integration and multi-track isolation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from mido import Message, MetaMessage, MidiFile, MidiTrack
import numpy as np
import pytest

from songgen.cover.silent_reranker_v7 import (
    compute_lead_slot_activity_and_silent_bars,
    load_silent_reranker_checkpoint,
    predict_v4_with_v7_harmony_36,
)
from songgen.cover.lead_harmony_v4 import load_v4_checkpoint, predict_v4_harmony_36


ROOT = Path(__file__).resolve().parents[1]
PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
V4_CKPT = ROOT / "outputs/arrangement_lead_harmony_v4/lead_harmony_v4.pt"
V7_CKPT = ROOT / "outputs/arrangement_lead_harmony_v7/checkpoints/V7_rank_plus_change_aux_s42.pt"


def _make_lead_only_with_silent_and_carryover(path: Path) -> list[tuple[int, int, int]]:
    """Create an 8-bar melody-only MIDI with:
    - Bars 1-2 (slots 0..3): active melody
    - Bar 3 (slots 4..5): genuine full-bar silence (0 active steps in both halves)
    - Bar 4 (slots 6..7): genuine full-bar silence
    - Bar 5 (slots 8..9): active melody ending with a note held across the barline into Bar 6!
    - Bar 6 (slots 10..11): carryover note covers steps 80..84 (slot 10 active -> NOT full silent bar!)
    - Bars 7-8 (slots 12..15): active melody
    """
    notes = [
        # Bar 1: C major
        (0, 60, 4), (4, 64, 4), (8, 67, 4), (12, 64, 4),
        # Bar 2: G major
        (16, 62, 4), (20, 67, 4), (24, 71, 4), (28, 67, 4),
        # Bars 3-4: genuine full-bar silence (steps 32..63 completely empty!)
        # Bar 5: A minor, with last note carrying 4 steps INTO Bar 6 (steps 76..84)
        (64, 69, 4), (68, 72, 4), (72, 76, 4), (76, 72, 8),
        # Bar 7: F major
        (96, 65, 4), (100, 69, 4), (104, 72, 4), (108, 69, 4),
        # Bar 8: C major
        (112, 60, 8), (120, 64, 8),
    ]
    midi = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=500000, time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    t1 = MidiTrack([MetaMessage("track_name", name="lead", time=0)])
    evs = []
    for pos, pitch, dur in notes:
        evs.append((pos * 120, Message("note_on", note=pitch, velocity=96, channel=0)))
        evs.append(((pos + dur) * 120, Message("note_off", note=pitch, velocity=0, channel=0)))
    evs.sort(key=lambda x: x[0])
    prev = 0
    for tick, msg in evs:
        t1.append(msg.copy(time=tick - prev))
        prev = tick
    midi.tracks.extend([t0, t1])
    midi.save(path)
    return notes


def test_silent_bar_mask_excludes_carryover_bar(tmp_path: Path):
    notes = _make_lead_only_with_silent_and_carryover(tmp_path / "mel.mid")
    active, silent = compute_lead_slot_activity_and_silent_bars(notes, bars=8)
    # Bars 3 & 4 -> slots 4,5,6,7 are strictly silent
    assert list(np.flatnonzero(silent)) == [4, 5, 6, 7]
    # Bar 6 (slot 10 has carryover from bar 5 step 76..84 -> active[10] == 4.0) MUST NOT be marked silent!
    assert active[10] == 4.0
    assert not silent[10] and not silent[11]


@pytest.mark.skipif(not (PLANNER.is_file() and V4_CKPT.is_file() and V7_CKPT.is_file()),
                    reason="Local checkpoints not present")
def test_v4_plus_v7_cli_isolation_and_multitrack_guard(tmp_path: Path):
    mel_mid = tmp_path / "mel_8bar.mid"
    notes = _make_lead_only_with_silent_and_carryover(mel_mid)

    # 1. Direct API check: V7 only touches silent slots [4..7], NEVER active or carryover slots!
    v4_m, v4_b = load_v4_checkpoint(V4_CKPT)
    v7_m, v7_b = load_silent_reranker_checkpoint(V7_CKPT)
    p_v4 = predict_v4_harmony_36(notes, 8, v4_m, v4_b)
    p_v7, info = predict_v4_with_v7_harmony_36(notes, 8, v4_m, v4_b, v7_m, v7_b)
    assert info["n_silent_full_bar_slots"] == 4
    assert info["changed_outside_silent_bars"] == 0
    _, silent = compute_lead_slot_activity_and_silent_bars(notes, bars=8)
    assert np.array_equal(p_v4[~silent], p_v7[~silent])

    # 2. CLI check: V4 + V7 runs cleanly with --midi-only and logs hashes in cover.json
    out_v7 = tmp_path / "out_v4_v7"
    r_ok = subprocess.run(
        [
            sys.executable, "-m", "songgen.cover.cover_song",
            str(mel_mid), str(PLANNER), "-", str(out_v7),
            "--style", "metal", "--arrangement-mode", "E", "--full-song",
            "--harmony-color-mode", "color_layer_v1",
            "--lead-harmony-checkpoint", str(V4_CKPT),
            "--silent-reranker-checkpoint", str(V7_CKPT),
            "--midi-only",
        ],
        capture_output=True, text=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    rep = json.loads((out_v7 / "cover.json").read_text(encoding="utf-8"))
    assert rep["weights_loaded"]["lead_harmony"] is not None
    assert rep["weights_loaded"]["silent_reranker"] is not None
    assert rep["silent_reranker_v7"]["n_silent_full_bar_slots"] == 4
    assert rep["silent_reranker_v7"]["changed_outside_silent_bars"] == 0

    # 3. Multi-track guard: normal multi-track mode WITHOUT --lead-harmony-checkpoint MUST NOT load V7!
    out_mt = tmp_path / "out_mt"
    r_mt = subprocess.run(
        [
            sys.executable, "-m", "songgen.cover.cover_song",
            str(mel_mid), str(PLANNER), "-", str(out_mt),
            "--style", "metal", "--arrangement-mode", "E", "--full-song",
            "--midi-only",
        ],
        capture_output=True, text=True,
    )
    assert r_mt.returncode == 0, r_mt.stderr
    rep_mt = json.loads((out_mt / "cover.json").read_text(encoding="utf-8"))
    assert rep_mt["weights_loaded"]["lead_harmony"] is None
    assert rep_mt["weights_loaded"]["silent_reranker"] is None

    # 4. Passing --silent-reranker-checkpoint WITHOUT --lead-harmony-checkpoint must fail cleanly!
    r_bad = subprocess.run(
        [
            sys.executable, "-m", "songgen.cover.cover_song",
            str(mel_mid), str(PLANNER), "-", str(tmp_path / "out_bad"),
            "--style", "metal", "--arrangement-mode", "E",
            "--silent-reranker-checkpoint", str(V7_CKPT),
            "--midi-only",
        ],
        capture_output=True, text=True,
    )
    assert r_bad.returncode != 0
    assert "lead-only" in (r_bad.stderr + r_bad.stdout).lower()
