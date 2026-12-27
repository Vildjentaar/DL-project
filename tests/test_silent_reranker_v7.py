"""Unit tests for V7 SilentBarTop3RerankerNet: C12 transposition invariance, strict silent-bar isolation,
outside-top-3 fallback preservation, and checkpoint round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from songgen.cover.silent_reranker_v7 import (
    SilentBarTop3RerankerNet,
    apply_silent_reranker_to_song,
    extract_silent_top3_spans,
    load_silent_reranker_checkpoint,
    save_silent_reranker_checkpoint,
)


def _synthetic_song_inputs(seed: int = 7, n_slots: int = 24):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n_slots, 24)).astype(np.float32)
    logp = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    locked = logp.argmax(axis=-1).astype(np.int64)
    # Force one silent slot to have locked outside raw top-3 to test fallback preservation
    order_8 = np.argsort(-logp[8], kind="stable")
    locked[8] = int(order_8[5])
    pchg = rng.uniform(0.05, 0.95, size=(n_slots,)).astype(np.float32)
    active_steps = np.full(n_slots, 6.0, dtype=np.float32)
    # Bars 4-5 (slots 8,9,10,11) are completely silent; bar 8 (slots 16,17) has half-bar rest only
    active_steps[8:12] = 0.0
    active_steps[16] = 0.0
    active_steps[17] = 4.0
    silent_mask = np.zeros(n_slots, dtype=bool)
    silent_mask[8:12] = True
    return logp, locked, pchg, active_steps, silent_mask


def test_silent_reranker_c12_transposition_invariance():
    logp, locked, pchg, active_steps, silent_mask = _synthetic_song_inputs()
    spans0 = extract_silent_top3_spans(logp, locked, pchg, active_steps, silent_mask)
    assert len(spans0) == 1 and len(spans0[0]["slots"]) == 4

    torch.manual_seed(0)
    model = SilentBarTop3RerankerNet(d_model=32, dropout=0.0, use_change_head=True).eval()
    pred0, info0 = apply_silent_reranker_to_song(model, spans0, locked, silent_mask, torch.device("cpu"), margin_tau=0.0)
    assert info0["n_outside_top3_preserved"] == 1
    assert pred0[8] == locked[8], "Slot where V4 locked choice is outside raw top-3 must keep V4 choice"
    assert np.array_equal(pred0[~silent_mask], locked[~silent_mask])

    for sh in range(1, 12):
        logp_s = np.roll(logp, 2 * sh, axis=-1)
        locked_s = (locked + 2 * sh) % 24
        spans_s = extract_silent_top3_spans(logp_s, locked_s, pchg, active_steps, silent_mask)
        assert np.allclose(spans0[0]["features"], spans_s[0]["features"], atol=1e-5), f"Feature drift at shift {sh}"
        pred_s, _ = apply_silent_reranker_to_song(model, spans_s, locked_s, silent_mask, torch.device("cpu"), margin_tau=0.0)
        assert np.array_equal((pred0 + 2 * sh) % 24, pred_s), f"Prediction drift at shift {sh}"


def test_silent_reranker_checkpoint_roundtrip(tmp_path: Path):
    logp, locked, pchg, active_steps, silent_mask = _synthetic_song_inputs(seed=11)
    spans = extract_silent_top3_spans(logp, locked, pchg, active_steps, silent_mask)
    torch.manual_seed(1)
    m1 = SilentBarTop3RerankerNet(d_model=32, dropout=0.0, use_change_head=True).eval()
    p1, _ = apply_silent_reranker_to_song(m1, spans, locked, silent_mask, torch.device("cpu"), margin_tau=0.05)

    ckpt = tmp_path / "reranker_test.pt"
    save_silent_reranker_checkpoint(ckpt, m1, margin_tau=0.05, meta={"seed": 1})
    m2, blob = load_silent_reranker_checkpoint(ckpt)
    p2, _ = apply_silent_reranker_to_song(m2, spans, locked, silent_mask, torch.device("cpu"), margin_tau=blob["margin_tau"])
    assert np.array_equal(p1, p2)
