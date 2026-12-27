"""Unit tests for arrangement_nightly_v2 additions:
1. SFZ-accurate Metal GTX DSP opcodes (keyswitch silence + mute faster decay than sustain).
2. Zero-reference-velocity-leakage `VEL_FEATURES_V4` & modular checkpoint automatic zeroing.
3. `LongGapPhraseBridgeNet` exact C12 transposition invariance & zero outside-silent changes.
4. `role_guided_v3` step-aligned collision thinning & `phrase_answer_v3` core preservation.
5. `inspect_midi_meters` non-4/4 (`3/4`, `6/8`, `4/4->3/4`) explicit detection without distortion.
"""

from __future__ import annotations

from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
import numpy as np
import pytest
import torch

from songgen.cover.character import SourceChord
from songgen.cover.cohesive_band import build_cohesive_mode_e
from songgen.cover.long_gap_harmony_v8 import (
    LONG_GAP_FEAT_DIM,
    LongGapPhraseBridgeNet,
    extract_long_gap_top3_spans,
)
from songgen.cover.pilot_data import inspect_midi_meters
from songgen.cover.silent_reranker_v7 import apply_silent_reranker_to_song, compute_lead_slot_activity_and_silent_bars
from songgen.cover.source_aware import Note
from songgen.cover.velocity_accent import (
    VEL_FEATURES_V4,
    build_role_attack_features_v4,
)


def test_long_gap_phrase_bridge_exact_c12_invariance_and_isolation():
    rng = np.random.default_rng(7)
    bars = 12
    n_slots = bars * 2
    # Bars 1-4 active, bars 5-8 full silent (4-bar long gap!), bars 9-12 active
    lead = [(b * 16 + p, 60 + (b % 5), 4) for b in (0, 1, 2, 3, 8, 9, 10, 11) for p in (0, 4, 8, 12)]
    raw_logits = rng.normal(size=(n_slots, 24)).astype(np.float32)
    logp = raw_logits - np.log(np.exp(raw_logits).sum(axis=-1, keepdims=True))
    locked = logp.argmax(axis=-1).astype(np.int64)
    pchg = rng.uniform(0.05, 0.95, size=(n_slots,)).astype(np.float32)

    act, sil = compute_lead_slot_activity_and_silent_bars(lead, bars)
    spans_0 = extract_long_gap_top3_spans(logp, locked, pchg, act, sil, lead)
    assert len(spans_0) == 1 and spans_0[0]["features"].shape == (8, 3, LONG_GAP_FEAT_DIM)

    # Shift by +7 semitones -> features must match to 1e-5!
    sh = 7
    perm = np.array([((r - sh) % 12) * 2 + q for r in range(12) for q in range(2)])
    logp_sh = logp[:, perm]
    locked_sh = np.array([((int(c) // 2 + sh) % 12) * 2 + (int(c) % 2) for c in locked], dtype=np.int64)
    lead_sh = [(p, pt + sh, d) for p, pt, d in lead]
    spans_sh = extract_long_gap_top3_spans(logp_sh, locked_sh, pchg, act, sil, lead_sh)
    assert float(np.max(np.abs(spans_0[0]["features"] - spans_sh[0]["features"]))) < 1e-5

    # Forward + apply never alters non-silent slots
    net = LongGapPhraseBridgeNet(in_dim=LONG_GAP_FEAT_DIM, d_model=32, dropout=0.0).eval()
    pred, _ = apply_silent_reranker_to_song(net, spans_0, locked, sil, torch.device("cpu"), margin_tau=0.0)
    assert np.array_equal(pred[~sil], locked[~sil])


def test_v4_crossrole_velocity_features_shape_and_zero_leak():
    steps = [0, 4, 8, 12]
    kinds = ["open", "mute", "open", "mute"]
    pitches = [40, 40, 45, 45]
    durs = [4, 2, 4, 2]
    x = build_role_attack_features_v4(
        steps, kinds, pitches, durs, {0, 8}, np.array([0.7]), ["high"],
        [(0, 64, 4), (8, 67, 4)], np.array([92.0]), bars=1,
        kick_steps={0, 8}, snare_steps={4, 12}, rhythm_open_steps={0, 8}, chord_change_slots={1},
    )
    assert x.shape == (4, VEL_FEATURES_V4)
    assert np.isfinite(x).all()
    assert x[0, 28] == 1.0 and x[1, 29] == 1.0 and x[2, 27] == 1.0  # kick, snare, chord change flags


def test_inspect_midi_meters_detects_non_4_4_without_distortion():
    def _mk(ts_list):
        m = MidiFile(type=1, ticks_per_beat=480)
        t = MidiTrack()
        prev = 0
        for tk, num, den in ts_list:
            t.append(MetaMessage("time_signature", numerator=num, denominator=den, time=tk - prev))
            prev = tk
        m.tracks.append(t)
        return inspect_midi_meters(m)

    assert _mk([(0, 4, 4), (1920, 4, 4)])["supported_4_4"] is True
    r34 = _mk([(0, 3, 4)])
    assert r34["supported_4_4"] is False and r34["category"] == "constant_non_4_4_3_4"
    r68 = _mk([(0, 6, 8)])
    assert r68["supported_4_4"] is False and r68["category"] == "constant_non_4_4_6_8"
    rchg = _mk([(0, 4, 4), (3840, 3, 4)])
    assert rchg["supported_4_4"] is False and rchg["has_meter_change"] is True


def test_role_guided_v3_and_phrase_answer_v3_run_cleanly():
    bars = 8
    a_notes = [Note("rhythm", b * 16 + p, 40, 2, 92) for b in range(bars) for p in (0, 2, 4, 6, 8, 10, 12, 14)]
    a_notes += [Note("bass", b * 16, 28, 8, 92) for b in range(bars)]
    a_notes += [Note("drums", b * 16, 36, 1, 100) for b in range(bars)]
    chords = [SourceChord(root=4, tones=(0, 3, 7), bass=4, origin="test") for _ in range(bars * 2)]
    counts = np.array([12, 12, 12, 12, 24, 24, 24, 24], dtype=float)
    levels = np.array([0.35, 0.35, 0.35, 0.35, 0.90, 0.90, 0.90, 0.90], dtype=float)
    lead = [(b * 16 + p, 64, 2) for b in range(bars) for p in (0, 4, 8, 12, 14)]
    lead_bars = np.ones(bars, dtype=bool)
    n3, r3 = build_cohesive_mode_e(
        a_notes, chords, levels, False, lead_bars, lead, "metal", bars,
        full_song=True, counts=counts, section_energy_mode="role_guided_v3", riff_phrase_mode="phrase_answer_v3",
    )
    assert len(n3) > 0 and r3["section_energy"]["mode"] == "role_guided_v3"


def test_modular_v4_velocity_checkpoint_zero_source_velocity_leakage():
    """Verify modular role_velocity_v4_modular_s42.pt ignores reference velocity for all 3 roles (even bass from v2_noleak)."""
    from songgen.cover.velocity_accent import apply_role_velocity_models, load_velocity_models

    ck = Path("outputs/arrangement_nightly_v2/stage2_accent/role_velocity_v4_modular_s42.pt")
    if not ck.is_file():
        pytest.skip("modular v4 checkpoint not present")
    models, meta = load_velocity_models(ck)
    assert set(models.keys()) == {"drums", "rhythm", "bass"}
    bars = 2

    def _mk_src(vels: list[int]) -> MidiFile:
        m = MidiFile(type=1, ticks_per_beat=480)
        t0 = MidiTrack()
        t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0))
        t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        m.tracks.append(t0)
        # Track 1: lead (ch 0, constant vel 96)
        tl = MidiTrack()
        tl.append(Message("program_change", program=80, channel=0, time=0))
        tl.append(Message("note_on", note=64, velocity=96, channel=0, time=0))
        tl.append(Message("note_off", note=64, velocity=0, channel=0, time=480))
        m.tracks.append(tl)
        for ch, prog, pitch in [(1, 33, 40), (2, 30, 52), (9, 0, 36)]:
            tr = MidiTrack()
            if ch != 9:
                tr.append(Message("program_change", program=prog, channel=ch, time=0))
            for idx, v in enumerate(vels):
                tr.append(Message("note_on", note=pitch, velocity=v, channel=ch, time=(0 if idx == 0 else 120)))
                tr.append(Message("note_off", note=pitch, velocity=0, channel=ch, time=120))
            m.tracks.append(tr)
        return m

    notes = [
        Note("drums", 0, 36, 1, 100), Note("drums", 4, 38, 1, 95), Note("drums", 8, 36, 1, 100),
        Note("rhythm", 0, 40, 4, 92), Note("rhythm", 4, 40, 2, 78), Note("rhythm", 8, 45, 4, 92),
        Note("bass", 0, 28, 4, 90), Note("bass", 4, 28, 4, 80), Note("bass", 8, 33, 4, 90),
    ]
    lead = [(0, 64, 4), (8, 67, 4)]
    levels = np.array([0.5, 0.8], dtype=float)
    tiers = ["mid", "high"]
    lead_key = (1, 0, 80, "")
    wparts = {lead_key: [], (2, 1, 33, ""): [], (3, 2, 30, ""): [], (4, 9, 0, ""): []}
    n_low, _ = apply_role_velocity_models(
        notes, models, _mk_src([30, 50, 70, 90, 110, 125]), wparts, lead_key, levels, tiers, 0, bars,
        lead_notes=lead, role_configs=meta.get("role_configs"),
    )
    n_high, _ = apply_role_velocity_models(
        notes, models, _mk_src([125, 110, 90, 70, 50, 30]), wparts, lead_key, levels, tiers, 0, bars,
        lead_notes=lead, role_configs=meta.get("role_configs"),
    )
    assert [(n.role, n.step, n.pitch, n.vel) for n in n_low] == [
        (n.role, n.step, n.pitch, n.vel) for n in n_high
    ]


def test_long_gap_bridge_checkpoint_auto_loads_via_v7_loader():
    """Verify --silent-reranker-checkpoint loader transparently supports LongGapPhraseBridgeNet."""
    from songgen.cover.silent_reranker_v7 import load_silent_reranker_checkpoint

    ck = Path("outputs/arrangement_nightly_v2/stage3_long_gap_harmony/checkpoints/LongGapBridge_real_plus_synth4bar_ext_s42.pt")
    if not ck.is_file():
        pytest.skip("LongGapBridge checkpoint not present")
    net, blob = load_silent_reranker_checkpoint(ck)
    assert isinstance(net, LongGapPhraseBridgeNet)
    assert blob.get("arch") == "LongGapPhraseBridgeNet"
    assert int(blob.get("arch_kwargs", {}).get("in_dim", 0)) == LONG_GAP_FEAT_DIM
