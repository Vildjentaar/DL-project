"""Unit tests for strictly melody-only contextual harmony prediction & sequence decoding (lead_harmony.py)."""

from __future__ import annotations

import numpy as np
import torch

from songgen.cover.lead_harmony import (
    LEAD_FEAT_DIM,
    ChordSequenceDecoder,
    LeadHarmonyNet,
    chord24_to_36,
    extract_lead_slot_features,
    load_lead_harmony_checkpoint,
    predict_lead_only_harmony_36,
    save_lead_harmony_checkpoint,
    transpose_lead_features,
)


def test_extract_lead_slot_features_transposition_equivariance_and_strong_vs_passing():
    # Bar 1: C4 held 4 sixteenths on beat 1 (strong + long), D4 passing 16th on step 3, E4 held 4 sixteenths on beat 3
    lead_c = [(0, 60, 4), (3, 62, 1), (8, 64, 4), (16, 67, 8)]
    lead_eb = [(p, pt + 3, d) for p, pt, d in lead_c]

    fc = extract_lead_slot_features(lead_c, bars=2)
    feb = extract_lead_slot_features(lead_eb, bars=2)
    assert fc.shape == (4, LEAD_FEAT_DIM)

    # Strong beat slot 0 has C (pc=0) > 0; passing slot 0 has D (pc=2) > 0 and NOT on strong beat!
    assert fc[0, 0] > 0.5
    assert fc[0, 2] == 0.0
    assert fc[0, 24 + 2] > 0.5

    # Exact transposition equivariance across all 5 pitch-class blocks + invariant metric block
    fc_shifted = transpose_lead_features(torch.from_numpy(fc), 3).numpy()
    assert np.allclose(fc_shifted, feb, atol=1e-6)


def test_lead_harmony_net_checkpoint_and_viterbi_decoder_roundtrip(tmp_path):
    torch.manual_seed(0)
    lead = [(0, 60, 4), (4, 64, 4), (8, 67, 4), (16, 69, 4), (24, 65, 8)]
    model = LeadHarmonyNet(hidden=48, num_layers=1, dropout=0.0).eval()
    # Build minimal valid decoder
    log_t = np.log(np.full((24, 24), 1.0 / 24.0, dtype=np.float32))
    log_init = np.log(np.full(24, 1.0 / 24.0, dtype=np.float32))
    rel_key = np.log(np.full((2, 24), 1.0 / 24.0, dtype=np.float32))
    dec = ChordSequenceDecoder(log_t, log_t, log_init, rel_key, trans_weight=0.3, key_weight=0.2)

    ckpt = tmp_path / "lh_test.pt"
    save_lead_harmony_checkpoint(ckpt, model, decoder=dec, meta={"test": True})
    loaded_m, loaded_d, meta = load_lead_harmony_checkpoint(ckpt)
    assert meta["test"] is True
    assert loaded_d is not None

    p1 = predict_lead_only_harmony_36(lead, bars=2, model=model, decoder=dec)
    p2 = predict_lead_only_harmony_36(lead, bars=2, model=loaded_m, decoder=loaded_d)
    assert p1.shape == (4,)
    assert np.array_equal(p1, p2)
    # Every predicted 36-class chord must be major (q=0) or minor (q=1), never power (q=2)
    assert all(int(c) % 3 in (0, 1) for c in p1)


def test_melody_only_full_song_cover_generates_band_and_preserves_groove(tmp_path):
    from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo
    from songgen.cover import band_cover
    from songgen.cover.band_plan import monophonic
    from songgen.cover.band_train import BandPlanner
    from songgen.cover.pilot_data import read_parts

    torch.manual_seed(0)
    # Minimal 1-track melody-only MIDI (4 bars)
    mid_in = MidiFile(ticks_per_beat=480)
    t0 = MidiTrack()
    t0.append(MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(MetaMessage("set_tempo", tempo=bpm2tempo(120), time=0))
    mid_in.tracks.append(t0)
    tm = MidiTrack()
    tm.name = "melody"
    tm.append(Message("program_change", channel=0, program=0, time=0))
    ev = []
    for b in range(4):
        for st, p in ((0, 60), (4, 64), (8, 67), (12, 64)):
            tk = (b * 16 + st) * 120
            ev.append((tk, 1, Message("note_on", channel=0, note=p, velocity=90)))
            ev.append((tk + 360, 0, Message("note_off", channel=0, note=p, velocity=0)))
    prev = 0
    for tk, _, m in sorted(ev, key=lambda x: (x[0], x[1])):
        tm.append(m.copy(time=tk - prev))
        prev = tk
    mid_in.tracks.append(tm)
    in_path = tmp_path / "mel_only.mid"
    mid_in.save(in_path)

    planner = BandPlanner(64, conditioned=True).eval()
    planner.groove_thresholds = [0.4] * 5
    lh_model = LeadHarmonyNet(hidden=48, num_layers=1, dropout=0.0).eval()
    lh_ckpt = tmp_path / "lh.pt"
    save_lead_harmony_checkpoint(lh_ckpt, lh_model)

    parts = read_parts(in_path.read_bytes())
    lead_key = band_cover.select_lead_key(parts, None)
    notes = monophonic(parts[lead_key])

    _, g_before = band_cover.plan(planner, notes, 4, "metal")
    out_mid = tmp_path / "cover_mel_only.mid"
    meta = band_cover.write_source_aware_cover(
        out_mid, planner, mid_in, parts, lead_key, notes, 4, 120, "metal",
        mode="E", full_song=True, harmony_color_mode="color_layer_v1",
        preserve_source_lead=True, lead_harmony_checkpoint=lh_ckpt,
    )
    _, g_after = band_cover.plan(planner, notes, 4, "metal")
    assert np.array_equal(g_before, g_after)
    assert meta["notes_by_role"]["bass"] > 0
    assert meta["notes_by_role"]["rhythm"] > 0
    assert meta["notes_by_role"]["drums"] > 0
    assert meta["notes_by_role"]["lead"] == len(notes)
