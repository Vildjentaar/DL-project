"""Unit tests for arrangement_model_dev_v3 upgrades:
1. BandPlannerV2 (`use_slot_attn=False` and `use_slot_attn=True`) exact C12 pitch equivariance
   (chords rotate by +shift, groove is pitch-invariant) & drop-in `load_planner` loading.
2. C12DynamicCRF exact partial-label NLL >= 0 (properly marginalizing `-100` unlabeled slots),
   exact C12 equivariance across transitions, marginals, and Viterbi decoding.
3. LeadHarmonyV8CRFNet exact C12 equivariance across emissions, forward-backward marginals,
   and Viterbi decoding, plus checkpoint save/load round-trip.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from songgen.cover.band_cover import load_planner
from songgen.cover.band_planner_v2 import BandPlannerV2
from songgen.cover.band_train import transpose_pitch
from songgen.cover.lead_harmony_v4 import transpose_mode_features
from songgen.cover.lead_harmony_v5 import v5_mode_dims
from songgen.cover.lead_harmony_v8_crf import (
    C12DynamicCRF,
    LeadHarmonyV8CRFNet,
    load_v8_crf_checkpoint,
    save_v8_crf_checkpoint,
)


@pytest.mark.parametrize("use_slot_attn", [False, True])
def test_band_planner_v2_c12_equivariance_and_shapes(use_slot_attn: bool):
    torch.manual_seed(0)
    m = BandPlannerV2(d_root=32, d_step=64, dropout=0.0, use_slot_attn=use_slot_attn).eval()
    x = torch.rand(2, 16, 20)
    x[..., :12] /= x[..., :12].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., 12:] = (x[..., 12:] > 0.6).float()
    style = torch.tensor([1, 2], dtype=torch.long)
    c0, g0 = m(x, style)
    assert c0.shape == (2, 16, 36) and g0.shape == (2, 16, 5, 8)
    for sh in (3, 7, 11):
        cs, gs = m(transpose_pitch(x, sh), style)
        c0_rot = c0.unflatten(-1, (12, 3)).roll(sh, dims=-2).flatten(-2)
        assert float((c0_rot - cs).abs().max().item()) < 1e-4
        assert float((g0 - gs).abs().max().item()) < 1e-4


def test_c12_dynamic_crf_partial_label_nll_and_viterbi():
    torch.manual_seed(1)
    crf = C12DynamicCRF(24)
    em = torch.randn(2, 12, 24, requires_grad=True)
    gt = torch.randn(2, 12, 2, requires_grad=True)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, 9:] = False
    y = torch.randint(0, 24, (2, 12))
    y[0, 3:6] = -100  # unlabeled slots must marginalize cleanly!
    y[1, 9:] = -100
    loss = crf.nll_loss(em, y, gt, mask)
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0
    loss.backward()
    assert em.grad is not None and torch.isfinite(em.grad).all()
    assert crf.trans_rel.grad is not None and torch.isfinite(crf.trans_rel.grad).all()

    mg = crf.forward_backward_marginals(em.detach(), gt.detach(), mask)
    probs = mg.exp()
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)), atol=1e-4)
    vit = crf.viterbi_decode(em.detach(), gt.detach(), mask)
    assert vit.shape == (2, 12) and int(vit.min()) >= 0 and int(vit.max()) < 24


def test_lead_harmony_v8_crf_exact_c12_equivariance_and_roundtrip(tmp_path: Path):
    n_pc, n_sc = v5_mode_dims("v5_full")
    torch.manual_seed(2)
    kw = {"n_pc_blocks": n_pc, "n_scalars": n_sc, "d_root": 32, "num_gru_layers": 1, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.0}
    m = LeadHarmonyV8CRFNet(**kw).eval()
    x = torch.rand(1, 16, 12 * n_pc + n_sc)
    out0 = m(x)
    em0, gt0 = out0["chord24_logits"], out0["crf_gates"]
    mg0 = m.crf.forward_backward_marginals(em0, gt0)
    vit0 = m.crf.viterbi_decode(em0, gt0)

    for sh in (5, 7):
        xs = transpose_mode_features(x, sh, n_pc)
        outs = m(xs)
        ems, gts = outs["chord24_logits"], outs["crf_gates"]
        mgs = m.crf.forward_backward_marginals(ems, gts)
        vits = m.crf.viterbi_decode(ems, gts)
        em0_r = em0.view(1, 16, 12, 2).roll(sh, dims=2).reshape(1, 16, 24)
        mg0_r = mg0.view(1, 16, 12, 2).roll(sh, dims=2).reshape(1, 16, 24)
        vit0_r = ((vit0 // 2 + sh) % 12) * 2 + (vit0 % 2)
        assert float((em0_r - ems).abs().max().item()) < 1e-4
        assert float((mg0_r - mgs).abs().max().item()) < 1e-4
        assert torch.equal(vit0_r, vits)

    ck = tmp_path / "v8_crf_test.pt"
    save_v8_crf_checkpoint(ck, m, feature_mode="v5_full", arch_kwargs=kw)
    m2, blob = load_v8_crf_checkpoint(ck)
    assert blob["format"] == "lead_harmony_v8_crf"
    assert torch.allclose(m2(x)["chord24_logits"], em0, atol=1e-5)


def test_load_planner_supports_band_planner_v2b_checkpoint():
    ck = Path("outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt")
    if not ck.is_file():
        pytest.skip("band_planner_v2b_s202.pt not present")
    m = load_planner(ck)
    assert isinstance(m, BandPlannerV2) and m.use_slot_attn is True
    assert len(m.groove_thresholds) == 5
