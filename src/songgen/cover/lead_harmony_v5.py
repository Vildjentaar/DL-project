"""Lead-only contextual harmony v5: Sparse-slot context features, density-gated C12-equivariant models,
and uncertainty-gated 2nd-stage contextual refinement.

Strictly melody-only: every feature depends SOLELY on monophonic melody notes (pos, pitch, dur)
and bar count. Preserves exact C12 transposition equivariance (100% verified by unit tests).
Does NOT touch BandPlanner.groove, Mode E defaults, or previous v3/v4 checkpoints.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import STEPS
from .lead_harmony import chord24_to_36
from .lead_harmony_v4 import (
    boundary_guided_rerank,
    extract_lead_v4_full_features,
    transpose_mode_features,
)

# V5 full feature layout [T, 260]:
#   [0:132]   V4 11 PC blocks (132 dims)
#   [132:204] Asymmetric left/right multi-scale PC blocks (6 * 12 = 72 dims):
#             left_1bar [t-2:t], right_1bar [t+1:t+3],
#             left_2bar [t-4:t], right_2bar [t+1:t+5],
#             left_4bar [t-8:t], right_4bar [t+1:t+9]
#   [204:228] Nearest reliable dense melody observation (2 * 12 = 24 dims):
#             last_reliable_pc (nearest s <= t with active_steps >= 3),
#             next_reliable_pc (nearest s >= t with active_steps >= 3)
#   [228:252] V4 24 transposition-invariant scalar cues
#   [252:260] 8 sparse-slot density, distance-to-observation & contiguous gap-structure scalars:
#             [is_sparse, is_empty, dist_prev_decay, dist_next_decay,
#              dist_prev_norm, dist_next_norm, gap_len_norm, pos_in_gap]
V5_FULL_FEAT_DIM = 260

V5_FEATURE_MODES = {
    "v4_156": (list(range(0, 132)), list(range(228, 252))),               # 11 PC + 24 sc = 156
    "v5_asym": (list(range(0, 204)), list(range(228, 252))),              # 17 PC + 24 sc = 228
    "v5_obs_only": (list(range(0, 132)) + list(range(204, 228)), list(range(228, 260))),  # 13 PC + 32 sc = 188
    "v5_full": (list(range(0, 228)), list(range(228, 260))),              # 19 PC + 32 sc = 260
}


def v5_mode_dims(mode: str) -> tuple[int, int]:
    pc_idx, sc_idx = V5_FEATURE_MODES[mode]
    return len(pc_idx) // 12, len(sc_idx)


def slice_v5_feature_mode(full_feats: np.ndarray | torch.Tensor, mode: str):
    pc_idx, sc_idx = V5_FEATURE_MODES[mode]
    return full_feats[..., pc_idx + sc_idx]


def extract_lead_v5_full_features(lead: list[tuple[int, int, int]], bars: int) -> np.ndarray:
    """Extract [n_slots, 260] strictly melody-only features with asymmetric L/R & nearest-observation context."""
    n_slots = max(1, int(bars) * 2)
    v4 = extract_lead_v4_full_features(lead, bars)  # [T, 156]: [0:132] PC + [132:156] scalars

    raw_pc = np.zeros((n_slots, 12), dtype=np.float32)
    active_steps = np.zeros(n_slots, dtype=np.float32)
    max_step = n_slots * STEPS
    for pos, pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0, p1 = max(0, int(pos)), min(max_step, int(pos + dur))
        pc = int(pitch) % 12
        for sl in range(p0 // STEPS, (p1 - 1) // STEPS + 1):
            ov = min(p1, (sl + 1) * STEPS) - max(p0, sl * STEPS)
            if ov > 0:
                raw_pc[sl, pc] += ov
                active_steps[sl] += ov

    def _norm(arr: np.ndarray) -> np.ndarray:
        s = arr.sum(axis=-1, keepdims=True)
        return np.where(s > 1e-6, arr / np.maximum(s, 1e-6), 0.0)

    out = np.zeros((n_slots, V5_FULL_FEAT_DIM), dtype=np.float32)
    out[:, 0:132] = v4[:, 0:132]
    out[:, 228:252] = v4[:, 132:156]

    # Asymmetric multi-scale left/right PC histograms via prefix sums
    csum = np.vstack([np.zeros((1, 12), dtype=np.float32), np.cumsum(raw_pc, axis=0)])
    idx = np.arange(n_slots)
    col = 132
    for span in (2, 4, 8):  # 1 bar, 2 bars, 4 bars
        l_lo = np.maximum(0, idx - span)
        l_hi = idx
        r_lo = np.minimum(n_slots, idx + 1)
        r_hi = np.minimum(n_slots, idx + 1 + span)
        out[:, col : col + 12] = _norm(csum[l_hi] - csum[l_lo])
        out[:, col + 12 : col + 24] = _norm(csum[r_hi] - csum[r_lo])
        col += 24

    # Nearest reliable dense melody observation (active_steps >= 3.0) + exact distance masks & gap structure
    raw_norm = _norm(raw_pc)
    reliable = active_steps >= 3.0
    is_sparse = active_steps <= 2.0
    is_empty = active_steps <= 1e-6

    last_idx = -1
    dist_prev = np.full(n_slots, 32.0, dtype=np.float32)
    has_prev = np.zeros(n_slots, dtype=bool)
    for t in range(n_slots):
        if reliable[t]:
            last_idx = t
        if last_idx >= 0:
            out[t, 204:216] = raw_norm[last_idx]
            dist_prev[t] = float(t - last_idx)
            has_prev[t] = True

    next_idx = -1
    dist_next = np.full(n_slots, 32.0, dtype=np.float32)
    has_next = np.zeros(n_slots, dtype=bool)
    for t in range(n_slots - 1, -1, -1):
        if reliable[t]:
            next_idx = t
        if next_idx >= 0:
            out[t, 216:228] = raw_norm[next_idx]
            dist_next[t] = float(next_idx - t)
            has_next[t] = True

    # Contiguous sparse run length & relative position inside the sparse gap
    gap_len = np.zeros(n_slots, dtype=np.float32)
    pos_in_gap = np.zeros(n_slots, dtype=np.float32)
    t = 0
    while t < n_slots:
        if is_sparse[t]:
            s0 = t
            while t < n_slots and is_sparse[t]:
                t += 1
            rlen = t - s0
            for k in range(s0, t):
                gap_len[k] = float(rlen)
                pos_in_gap[k] = float(k - s0) / float(max(1, rlen - 1)) if rlen > 1 else 0.5
        else:
            t += 1

    out[:, 252] = is_sparse.astype(np.float32)
    out[:, 253] = is_empty.astype(np.float32)
    out[:, 254] = np.where(has_prev, np.exp(-dist_prev / 4.0), 0.0).astype(np.float32)
    out[:, 255] = np.where(has_next, np.exp(-dist_next / 4.0), 0.0).astype(np.float32)
    out[:, 256] = np.clip(dist_prev / 16.0, 0.0, 1.0)
    out[:, 257] = np.clip(dist_next / 16.0, 0.0, 1.0)
    out[:, 258] = np.clip(gap_len / 16.0, 0.0, 1.0)
    out[:, 259] = pos_in_gap
    return out


class CompactSparseContextNet(nn.Module):
    """Small standalone C12-equivariant contextual classifier (~100K params) for fast Solution A feature ablations."""

    def __init__(self, n_pc_blocks: int, n_scalars: int, *, d_root: int = 44, dropout: float = 0.28):
        super().__init__()
        self.n_pc_blocks = n_pc_blocks
        self.n_scalars = n_scalars
        self.in_dim = 12 * n_pc_blocks + n_scalars
        self.d_root = d_root

        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.circ1 = nn.Linear(d_root * 12, d_root)
        self.norm1 = nn.LayerNorm(d_root)
        self.gru = nn.GRU(d_root, d_root // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm2 = nn.LayerNorm(d_root)
        self.circ2 = nn.Linear(d_root * 12, d_root)
        self.norm3 = nn.LayerNorm(d_root)
        self.drop = nn.Dropout(dropout)

        self.root_out = nn.Linear(d_root, 1)
        self.qual_out = nn.Linear(d_root, 2)
        self.boundary_head = nn.Sequential(
            nn.Linear(d_root * 4 + n_scalars, d_root),
            nn.GELU(),
            nn.Linear(d_root, 1),
        )

    def _circ_mix(self, h: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        b, t, _, d = h.shape
        g = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * d)
        return norm(h + F.gelu(lin(g)))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(self.n_pc_blocks)]
        non_pc = x[..., 12 * self.n_pc_blocks :].unsqueeze(-2).expand(b, t, 12, self.n_scalars)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)

        h = self.in_proj(rel_in)
        h = self._circ_mix(h, self.circ1, self.norm1)
        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_g, _ = self.gru(h_bt)
        h = self.norm2(h + h_g.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h = self._circ_mix(h, self.circ2, self.norm3)
        h = self.drop(h)

        root_logits = self.root_out(h).squeeze(-1)
        qual_logits = self.qual_out(h)
        chord24_logits = (root_logits.unsqueeze(-1) + qual_logits).flatten(-2)

        h_prev = torch.cat([h[:, :1], h[:, :-1]], dim=1)
        dh = (h - h_prev).abs()
        b_feat = torch.cat([h.mean(2), h.max(2).values, dh.mean(2), dh.max(2).values, x[..., 12 * self.n_pc_blocks :]], dim=-1)
        change_logits = self.boundary_head(b_feat).squeeze(-1)
        return {"root_logits": root_logits, "qual_logits": qual_logits, "chord24_logits": chord24_logits, "change_logits": change_logits}


class EquivariantLeadHarmonyV5Net(nn.Module):
    """Full C12-equivariant V5 network with Density-Gated Local/Contextual Fusion.

    Uses a learned transposition-invariant density gate conditioned on slot sparsity & observation
    distances so sparse slots rely more heavily on multi-bar BiGRU + Full-Song Self-Attention context
    while dense slots retain sharp local melodic precision.
    """

    def __init__(
        self,
        n_pc_blocks: int,
        n_scalars: int,
        *,
        d_root: int = 64,
        num_gru_layers: int = 2,
        num_attn_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.32,
    ):
        super().__init__()
        self.n_pc_blocks = n_pc_blocks
        self.n_scalars = n_scalars
        self.in_dim = 12 * n_pc_blocks + n_scalars
        self.d_root = d_root
        self.num_gru_layers = num_gru_layers
        self.num_attn_layers = num_attn_layers
        self.n_heads = n_heads

        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.circ1 = nn.Linear(d_root * 12, d_root)
        self.norm1 = nn.LayerNorm(d_root)

        self.gru = nn.GRU(
            d_root, d_root // 2, num_layers=num_gru_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.norm2 = nn.LayerNorm(d_root)
        self.circ2 = nn.Linear(d_root * 12, d_root)
        self.norm3 = nn.LayerNorm(d_root)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_root, nhead=n_heads, dim_feedforward=d_root * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers, enable_nested_tensor=False)
        self.norm4 = nn.LayerNorm(d_root)
        self.circ3 = nn.Linear(d_root * 12, d_root)
        self.norm5 = nn.LayerNorm(d_root)

        # Density-gated fusion between local+GRU representation (h_local) and full-song context (h_ctx)
        self.density_gate = nn.Sequential(
            nn.Linear(n_scalars, d_root),
            nn.GELU(),
            nn.Linear(d_root, d_root),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout(dropout)

        self.root_out = nn.Linear(d_root, 1)
        self.qual_out = nn.Linear(d_root, 2)
        self.boundary_head = nn.Sequential(
            nn.Linear(d_root * 4 + n_scalars, d_root),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_root, 1),
        )

    def _circ_mix(self, h: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        b, t, _, d = h.shape
        g = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * d)
        return norm(h + F.gelu(lin(g)))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        scalars = x[..., 12 * self.n_pc_blocks :]
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(self.n_pc_blocks)]
        non_pc = scalars.unsqueeze(-2).expand(b, t, 12, self.n_scalars)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)

        h = self.in_proj(rel_in)
        h = self._circ_mix(h, self.circ1, self.norm1)

        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_gru, _ = self.gru(h_bt)
        h_local = self.norm2(h + h_gru.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h_local = self._circ_mix(h_local, self.circ2, self.norm3)

        h_bt2 = h_local.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        kpm = key_padding_mask.unsqueeze(1).expand(b, 12, t).reshape(b * 12, t) if key_padding_mask is not None else None
        h_att = self.attn(h_bt2, src_key_padding_mask=kpm)
        h_ctx = self.norm4(h_local + h_att.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h_ctx = self._circ_mix(h_ctx, self.circ3, self.norm5)

        # Transposition-invariant density gate: [B, T, 1, D] blends local vs full-song attention context
        gate = self.density_gate(scalars).unsqueeze(2)
        h_final = self.drop((1.0 - gate) * h_local + gate * h_ctx)

        root_logits = self.root_out(h_final).squeeze(-1)
        qual_logits = self.qual_out(h_final)
        chord24_logits = (root_logits.unsqueeze(-1) + qual_logits).flatten(-2)

        h_prev = torch.cat([h_final[:, :1], h_final[:, :-1]], dim=1)
        dh = (h_final - h_prev).abs()
        b_feat = torch.cat([
            h_final.mean(2), h_final.max(2).values,
            dh.mean(2), dh.max(2).values,
            scalars,
        ], dim=-1)
        change_logits = self.boundary_head(b_feat).squeeze(-1)
        return {"root_logits": root_logits, "qual_logits": qual_logits, "chord24_logits": chord24_logits, "change_logits": change_logits}


class UncertaintyContextRefinerNet(nn.Module):
    """Solution B: Compact C12-equivariant 2nd-stage uncertainty-gated probability sequence refiner.

    Reads 1st-stage chord log-probabilities [B, T, 24] + slot uncertainty (entropy, top1-top2 margin)
    + sparse/distance scalars [B, T, n_sc], and outputs a residual logit adjustment gated by uncertainty
    so high-confidence slots remain crisp while uncertain/sparse slots borrow from surrounding and
    distant parallel harmonic progressions!
    """

    def __init__(self, n_scalars: int = 32, *, d_root: int = 32, dropout: float = 0.25):
        super().__init__()
        self.n_scalars = n_scalars
        self.d_root = d_root
        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        # Per-root input: 24 rotated stage-1 probs (12 roots * 2 quals) + 2 uncertainty scalars + n_scalars
        in_d = 24 + 2 + n_scalars
        self.in_proj = nn.Sequential(nn.Linear(in_d, d_root), nn.LayerNorm(d_root), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d_root, d_root // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm1 = nn.LayerNorm(d_root)
        enc = nn.TransformerEncoderLayer(d_model=d_root, nhead=4, dim_feedforward=d_root * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        self.norm2 = nn.LayerNorm(d_root)
        self.circ = nn.Linear(d_root * 12, d_root)
        self.norm3 = nn.LayerNorm(d_root)
        self.delta_head = nn.Linear(d_root, 2)  # residual [delta_maj, delta_min] per root
        # Uncertainty gate: scales residual based on normalized entropy, margin, and sparsity
        self.unc_gate = nn.Sequential(nn.Linear(2 + n_scalars, 24), nn.GELU(), nn.Linear(24, 1), nn.Sigmoid())
        # Initialize residual head near zero so refiner starts as identity!
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, stage1_logp24: torch.Tensor, scalars: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # stage1_logp24: [B, T, 24] normalized log-probabilities
        b, t, _ = stage1_logp24.shape
        probs = stage1_logp24.exp()  # [B, T, 24]
        ent = -(probs * stage1_logp24).sum(dim=-1, keepdim=True) / float(np.log(24.0))  # [B, T, 1] in [0, 1]
        top2 = torch.topk(stage1_logp24, k=2, dim=-1).values
        margin = torch.clamp((top2[..., :1] - top2[..., 1:2]) / 3.0, 0.0, 1.0)  # [B, T, 1]
        unc_sc = torch.cat([ent, margin, scalars], dim=-1)  # [B, T, 2 + n_sc]

        # Rotate stage-1 probs relative to each candidate root r in 0..11 -> [B, T, 12, 24]
        p12 = probs.unflatten(-1, (12, 2))  # [B, T, 12, 2]
        p_rot = p12[:, :, self.rel_idx, :].reshape(b, t, 12, 24)
        sc_exp = unc_sc.unsqueeze(-2).expand(b, t, 12, 2 + self.n_scalars)
        x = torch.cat([p_rot, sc_exp], dim=-1)

        h = self.in_proj(x)
        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        hg, _ = self.gru(h_bt)
        h = self.norm1(h + hg.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h_bt2 = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        kpm = key_padding_mask.unsqueeze(1).expand(b, 12, t).reshape(b * 12, t) if key_padding_mask is not None else None
        ha = self.attn(h_bt2, src_key_padding_mask=kpm)
        h = self.norm2(h + ha.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        g = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * self.d_root)
        h = self.norm3(h + F.gelu(self.circ(g)))

        delta = self.delta_head(h).flatten(-2)  # [B, T, 24]
        gate = self.unc_gate(unc_sc)            # [B, T, 1]
        return stage1_logp24 + gate * delta


def save_v5_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    arch: str,
    feature_mode: str,
    arch_kwargs: dict,
    rerank_cfg: dict | None = None,
    temperature: float = 1.0,
    sparse_temperature: float | None = None,
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "format": "lead_harmony_v5",
        "arch": arch,
        "feature_mode": feature_mode,
        "arch_kwargs": arch_kwargs,
        "rerank_cfg": rerank_cfg,
        "temperature": float(temperature),
        "sparse_temperature": float(sparse_temperature) if sparse_temperature is not None else None,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_v5_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    arch = blob["arch"]
    kw = {**blob["arch_kwargs"], "dropout": 0.0}
    if arch == "v5_equiv":
        model = EquivariantLeadHarmonyV5Net(**kw)
    elif arch == "compact_sparse":
        model = CompactSparseContextNet(**kw)
    else:
        raise ValueError(f"Unknown v5 arch: {arch}")
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


@torch.inference_mode()
def predict_v5_harmony_36(
    lead: list[tuple[int, int, int]],
    bars: int,
    model: nn.Module,
    blob: dict,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    full_f = extract_lead_v5_full_features(lead, bars)
    feats = slice_v5_feature_mode(full_f, blob["feature_mode"])
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
    out = model(x)
    lg = out["chord24_logits"][0].cpu().numpy()
    temp = float(blob.get("temperature", 1.0))
    lg = lg / max(temp, 1e-3)
    logp24 = lg - np.logaddexp.reduce(lg, axis=-1, keepdims=True)
    rcfg = blob.get("rerank_cfg")
    if rcfg is not None:
        p_chg = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
        path24 = boundary_guided_rerank(logp24, p_chg, **rcfg)
    else:
        path24 = logp24.argmax(axis=-1)
    return chord24_to_36(path24)
