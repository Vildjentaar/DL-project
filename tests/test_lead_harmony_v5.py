"""Unit tests for lead_harmony_v5.py: sparse-context features, exact C12 equivariance across
CompactSparseContextNet, EquivariantLeadHarmonyV5Net, and UncertaintyContextRefinerNet,
plus checkpoint roundtrip (purely synthetic inputs).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony_v4 import transpose_mode_features
from songgen.cover.lead_harmony_v5 import (
    V5_FULL_FEAT_DIM,
    CompactSparseContextNet,
    EquivariantLeadHarmonyV5Net,
    UncertaintyContextRefinerNet,
    extract_lead_v5_full_features,
    load_v5_checkpoint,
    predict_v5_harmony_36,
    save_v5_checkpoint,
    slice_v5_feature_mode,
    v5_mode_dims,
)


def test_v5_sparse_features_distance_masks_and_c12_equivariance():
    # 4 bars = 8 slots: slots 0,1 dense; slots 2,3,4 empty (3-slot gap!); slot 5 dense; slots 6,7 empty
    lead_c = [(0, 60, 4), (4, 64, 4), (8, 67, 4), (40, 65, 4), (44, 69, 4)]
    lead_e = [(p, pt + 4, d) for p, pt, d in lead_c]

    fc = extract_lead_v5_full_features(lead_c, bars=4)
    fe = extract_lead_v5_full_features(lead_e, bars=4)
    assert fc.shape == (8, V5_FULL_FEAT_DIM)

    # Slot 2 is empty (is_sparse=1, is_empty=1), nearest prev reliable is slot 1 (dist=1), nearest next is slot 5 (dist=3)
    assert fc[2, 252] == 1.0 and fc[2, 253] == 1.0
    assert np.isclose(fc[2, 254], np.exp(-1.0 / 4.0), atol=1e-5)
    assert np.isclose(fc[2, 255], np.exp(-3.0 / 4.0), atol=1e-5)
    assert np.isclose(fc[2, 258], 3.0 / 16.0, atol=1e-5)
    # Last reliable PC at slot 2 matches slot 1's G (pc=7); next reliable PC matches slot 5's F/A (pc=5,9)
    assert fc[2, 204 + 7] > 0.9
    assert fc[2, 216 + 5] > 0.4 and fc[2, 216 + 9] > 0.4

    # Exact transposition equivariance of features + all 3 v5 models!
    n_pc, n_sc = v5_mode_dims("v5_full")
    xc = torch.from_numpy(slice_v5_feature_mode(fc, "v5_full"))
    xe = torch.from_numpy(slice_v5_feature_mode(fe, "v5_full"))
    assert torch.allclose(transpose_mode_features(xc, 4, n_pc), xe, atol=1e-5)

    torch.manual_seed(0)
    for model in (
        CompactSparseContextNet(n_pc, n_sc, d_root=24, dropout=0.0).eval(),
        EquivariantLeadHarmonyV5Net(n_pc, n_sc, d_root=24, num_gru_layers=1, num_attn_layers=1, n_heads=4, dropout=0.0).eval(),
    ):
        with torch.inference_mode():
            oc = model(xc.unsqueeze(0))
            oe = model(xe.unsqueeze(0))
            assert torch.allclose(oc["root_logits"].roll(4, dims=-1), oe["root_logits"], atol=1e-4)
            assert torch.allclose(oc["chord24_logits"].roll(8, dims=-1), oe["chord24_logits"], atol=1e-4)
            assert torch.allclose(oc["change_logits"], oe["change_logits"], atol=1e-4)

    # UncertaintyContextRefinerNet exact C12 equivariance
    refiner = UncertaintyContextRefinerNet(n_scalars=n_sc, d_root=16, dropout=0.0).eval()
    # Non-zero delta_head weights to verify equivariance non-trivially
    torch.nn.init.normal_(refiner.delta_head.weight, std=0.1)
    logp_c = F.log_softmax(torch.randn(1, 8, 24), dim=-1)
    logp_e = logp_c.roll(8, dims=-1)
    sc = xc[:, 12 * n_pc :].unsqueeze(0)
    with torch.inference_mode():
        rc = refiner(logp_c, sc)
        re = refiner(logp_e, sc)
        assert torch.allclose(rc.roll(8, dims=-1), re, atol=1e-4)


def test_v5_checkpoint_roundtrip(tmp_path):
    lead = [(0, 60, 4), (4, 64, 4), (24, 67, 4), (28, 71, 4)]
    n_pc, n_sc = v5_mode_dims("v5_full")
    kw = {"n_pc_blocks": n_pc, "n_scalars": n_sc, "d_root": 24, "num_gru_layers": 1, "num_attn_layers": 1, "n_heads": 4}
    torch.manual_seed(2)
    m = EquivariantLeadHarmonyV5Net(**kw, dropout=0.0).eval()
    p = tmp_path / "v5_test.pt"
    save_v5_checkpoint(p, m, arch="v5_equiv", feature_mode="v5_full", arch_kwargs=kw, temperature=1.08)
    lm, blob = load_v5_checkpoint(p)
    p1 = predict_v5_harmony_36(lead, 2, m, blob)
    p2 = predict_v5_harmony_36(lead, 2, lm, blob)
    assert np.array_equal(p1, p2)
    assert all(int(c) % 3 in (0, 1) for c in p1)
