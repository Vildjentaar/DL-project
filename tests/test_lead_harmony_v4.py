"""Unit tests for lead_harmony_v4.py: extended melody-only features, C12 equivariance,
boundary-guided close-margin reranker, checkpoint roundtrip, and BandPlanner groove invariance.
"""

from __future__ import annotations

import numpy as np
import torch

from songgen.cover.lead_harmony_v4 import (
    V4_FULL_FEAT_DIM,
    EquivariantLeadHarmonyNet,
    HybridContextHarmonyNet,
    boundary_guided_rerank,
    extract_lead_v4_full_features,
    load_v4_checkpoint,
    mode_dims,
    predict_v4_harmony_36,
    save_v4_checkpoint,
    slice_feature_mode,
    transpose_mode_features,
)


def test_v4_extended_features_and_c12_model_transposition_equivariance():
    lead_c = [(0, 60, 4), (3, 62, 1), (8, 64, 4), (16, 67, 8), (24, 67, 4), (32, 65, 4)]
    lead_g = [(p, pt + 7, d) for p, pt, d in lead_c]

    fc_full = extract_lead_v4_full_features(lead_c, bars=4)
    fg_full = extract_lead_v4_full_features(lead_g, bars=4)
    assert fc_full.shape == (8, V4_FULL_FEAT_DIM)

    n_pc, n_sc = mode_dims("wide_fine")
    fc = slice_feature_mode(fc_full, "wide_fine")
    fg = slice_feature_mode(fg_full, "wide_fine")
    fc_rot = transpose_mode_features(torch.from_numpy(fc), 7, n_pc).numpy()
    assert np.allclose(fc_rot, fg, atol=1e-5)

    # Exact C12 equivariance of EquivariantLeadHarmonyNet
    torch.manual_seed(0)
    eq_m = EquivariantLeadHarmonyNet(n_pc, n_sc, d_root=32, num_gru_layers=1, num_attn_layers=1, dropout=0.0).eval()
    with torch.inference_mode():
        o_c = eq_m(torch.from_numpy(fc).unsqueeze(0))
        o_g = eq_m(torch.from_numpy(fg).unsqueeze(0))
        assert torch.allclose(o_c["root_logits"].roll(7, dims=-1), o_g["root_logits"], atol=1e-4)
        assert torch.allclose(o_c["chord24_logits"].roll(14, dims=-1), o_g["chord24_logits"], atol=1e-4)
        assert torch.allclose(o_c["change_logits"], o_g["change_logits"], atol=1e-4)


def test_boundary_guided_rerank_respects_margin_and_change_evidence():
    # 4 slots:
    # Slot 0: chord 0 dominates
    # Slot 1: close margin (0.15) between chord 2 and prev chord 0, p_change=0.05 (strong stay!) -> stays at 0
    # Slot 2: close margin (0.15) between prev chord 0 and alt chord 6, p_change=0.95 (strong change!) -> promotes 6
    # Slot 3: huge margin (4.0) for chord 10, p_change=0.01 -> MUST NOT override confident chord 10!
    logp = np.full((4, 24), -5.0, dtype=np.float32)
    logp[0, 0] = -0.1
    logp[1, 2] = -0.60; logp[1, 0] = -0.75
    logp[2, 0] = -0.60; logp[2, 6] = -0.75
    logp[3, 10] = -0.05; logp[3, 6] = -4.05
    p_chg = np.array([0.5, 0.05, 0.95, 0.01], dtype=np.float32)

    path = boundary_guided_rerank(logp, p_chg, margin_thr=0.65, stay_thr=0.30, chg_thr=0.70, stay_boost=0.40, chg_boost=0.40)
    assert path.tolist() == [0, 0, 6, 10]


def test_v4_checkpoint_roundtrip_hybrid_and_equivariant(tmp_path):
    lead = [(0, 60, 4), (4, 64, 4), (8, 67, 4), (16, 69, 4), (24, 65, 8)]
    n_pc, n_sc = mode_dims("wide_fine")
    torch.manual_seed(1)
    for arch, cls, kw in (
        ("hybrid", HybridContextHarmonyNet, {"n_pc_blocks": n_pc, "n_scalars": n_sc, "hidden": 64, "num_gru_layers": 1, "num_attn_layers": 1, "n_heads": 4}),
        ("equivariant", EquivariantLeadHarmonyNet, {"n_pc_blocks": n_pc, "n_scalars": n_sc, "d_root": 32, "num_gru_layers": 1, "num_attn_layers": 1, "n_heads": 4}),
    ):
        m = cls(**kw, dropout=0.0).eval()
        rcfg = {"margin_thr": 0.65, "stay_thr": 0.30, "chg_thr": 0.70, "stay_boost": 0.35, "chg_boost": 0.35}
        p = tmp_path / f"{arch}.pt"
        save_v4_checkpoint(p, m, arch=arch, feature_mode="wide_fine", arch_kwargs=kw, rerank_cfg=rcfg, meta={"ok": True})
        lm, blob = load_v4_checkpoint(p)
        pred1 = predict_v4_harmony_36(lead, 2, m, blob)
        pred2 = predict_v4_harmony_36(lead, 2, lm, blob)
        assert np.array_equal(pred1, pred2)
        assert all(int(c) % 3 in (0, 1) for c in pred1)
