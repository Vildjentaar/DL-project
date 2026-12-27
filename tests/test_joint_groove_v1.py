"""Unit tests for Stage 2 Joint Bass–Guitar–Kick (BGK) groove predictor.

Verifies:
1. Canonical bit order `bit2=bass, bit1=guitar, bit0=kick` (`000`, `110`, `111`).
2. Partial-label marginalization:
   - Missing kick (`-1`) with observed `bass=1, guitar=1` maximizes P(110)+P(111) and does NOT force kick=0!
   - Full-only mode (`use_partial=False`) gives 0 loss on partially observed rows.
   - All-3-unobserved rows (`[-1, -1, -1]`) produce EXACT 0.0 loss and EXACT 0.0 gradient!
3. Frozen V2b harmony invariance: after optimizing joint head (and even after unfreezing last groove block),
   `max_abs_diff(chords_before, chords_after) == 0.0`!
4. Exact C12 pitch-transposition invariance of the joint 8-class groove logits (< 1e-4 on CPU).
5. Both decoding modes (`marginal` vs `joint_argmax`) and checkpoint save/load round-trip.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from songgen.cover.band_planner_v2 import BandPlannerV2
from songgen.cover.band_train import transpose_pitch
from songgen.cover.joint_groove import (
    BGK_STATE_BITS,
    BGK_STATE_LABELS,
    BandPlannerV2Joint,
    configure_v2b_trainability,
    decode_joint_bgk_argmax,
    joint_bgk_loss,
    load_joint_groove_checkpoint,
    marginalize_joint_probs8,
    save_joint_groove_checkpoint,
)


def test_canonical_bgk_bit_order():
    assert BGK_STATE_LABELS[0] == "000" and BGK_STATE_BITS[0] == (0, 0, 0)
    assert BGK_STATE_LABELS[6] == "110" and BGK_STATE_BITS[6] == (1, 1, 0)  # bass=1, guitar=1, kick=0
    assert BGK_STATE_LABELS[7] == "111" and BGK_STATE_BITS[7] == (1, 1, 1)  # all 3 hit


def test_partial_label_marginalization_and_unobserved_masking():
    # Case 1: All 3 roles unobserved -> exact 0.0 loss & 0.0 gradient
    logits = torch.randn(2, 4, 8, requires_grad=True)
    tgt_unobs = torch.full((2, 4, 3), -1.0)
    loss_u, cnt_u = joint_bgk_loss(logits, tgt_unobs, use_partial=True)
    assert float(loss_u.item()) == 0.0 and cnt_u["active_steps"] == 0 and cnt_u["unobserved_steps"] == 8
    loss_u.backward()
    assert float(logits.grad.abs().max().item()) == 0.0

    # Case 2: Drumless row (bass=1, guitar=1, kick=-1 unobserved!)
    # Compatible states are ONLY 110 (idx 6) and 111 (idx 7).
    logits_p = torch.zeros(1, 1, 8, requires_grad=True)
    tgt_part = torch.tensor([[[1.0, 1.0, -1.0]]])

    # Full-only mode must ignore partial row completely (loss == 0)
    loss_full_only, cnt_f = joint_bgk_loss(logits_p, tgt_part, use_partial=False)
    assert float(loss_full_only.item()) == 0.0 and cnt_f["active_steps"] == 0 and cnt_f["partial_steps"] == 1

    # Partial marginal mode: P(110)+P(111) = 2/8 = 0.25 -> exact NLL = -log(0.25) = log(4)
    loss_part, cnt_p = joint_bgk_loss(logits_p, tgt_part, use_partial=True)
    assert cnt_p["active_steps"] == 1
    assert abs(float(loss_part.item()) - float(torch.log(torch.tensor(4.0)))) < 1e-5
    loss_part.backward()
    grad = logits_p.grad[0, 0]
    # Crucial: states 110 (kick=0) and 111 (kick=1) MUST receive identical negative gradients (NEVER forcing kick=0!)
    assert abs(float(grad[6] - grad[7])) < 1e-6
    assert float(grad[6]) < 0.0 and float(grad[7]) < 0.0
    # Incompatible states 0..5 receive equal positive gradients
    assert all(float(grad[c]) > 0.0 for c in range(6))


def test_frozen_harmony_exact_zero_shift_and_c12_groove_invariance(tmp_path: Path):
    torch.manual_seed(42)
    base = BandPlannerV2(d_root=32, d_step=64, dropout=0.1, use_slot_attn=True).eval()
    model = BandPlannerV2Joint(base, head_type="joint8", head_hidden=48, head_dropout=0.1, decode_mode="marginal")
    configure_v2b_trainability(model.base, unfreeze_last_groove_block=True)

    x = torch.rand(2, 16, 20)
    x[..., :12] /= x[..., :12].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., 12:] = (x[..., 12:] > 0.6).float()
    style = torch.tensor([1, 2], dtype=torch.long)

    with torch.inference_mode():
        ch_before, _ = base(x, style)

    # Run 2 optimization steps with unfreeze_last_groove_block=True
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    tgt = torch.randint(0, 2, (2, 16, 3, 8)).float()
    tgt[1, :, 2, :] = -1.0  # drumless sample
    for _ in range(2):
        opt.zero_grad()
        ch, _, lg8 = model.forward_all(x, style)
        loss, _ = joint_bgk_loss(lg8, tgt, use_partial=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        ch_after, g_marg, lg8_0 = model.forward_all(x, style)
        # Frozen harmony logits MUST be 100% IDENTICAL (0.0 diff)!
        assert float((ch_before - ch_after).abs().max().item()) == 0.0
        # C12 transposition invariance of 8-class joint logits
        for sh in (3, 7):
            _, _, lg8_s = model.forward_all(transpose_pitch(x, sh), style)
            assert float((lg8_0 - lg8_s).abs().max().item()) < 1e-4

        # Check both decode modes
        probs8 = F.softmax(lg8_0, dim=2).permute(0, 1, 3, 2)
        marg = marginalize_joint_probs8(probs8)
        bits = decode_joint_bgk_argmax(probs8)
        assert marg.shape == (2, 16, 8, 3) and bits.shape == (2, 16, 8, 3)

    # Round-trip save/load
    ck = tmp_path / "joint_test.pt"
    save_joint_groove_checkpoint(ck, model, groove_thresholds=[0.41, 0.31, 0.45, 0.26, 0.27])
    m2, blob = load_joint_groove_checkpoint(ck, decode_mode_override="joint_argmax")
    assert blob["arch"] == "band_planner_v2_joint" and m2.decode_mode == "joint_argmax"
    with torch.inference_mode():
        c2, g2 = m2(x, style)
        assert float((c2 - ch_before).abs().max().item()) == 0.0
        assert g2.shape == (2, 16, 5, 8)
