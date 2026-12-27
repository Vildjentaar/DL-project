"""Lead-only contextual harmony v4 architectures, extended melody-only features, and boundary-guided reranking.

Strictly melody-only: every feature and prediction depends SOLELY on monophonic melody notes
(pos, pitch, dur) and bar count — NEVER on bass, backing tracks, chord markers, reference key,
or future chord labels. Offline bidirectional melody context across the full song is used.
BandPlanner.groove remains 100% untouched (0.0 groove logit drift).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import STEPS
from .lead_harmony import (
    LEAD_FEAT_DIM,
    chord24_to_36,
    extract_lead_slot_features,
)

# Feature block dimensions (all PC blocks are exact multiples of 12 for 100% exact transposition!)
#   base_v3     : 72 dims  = 5*12 PC blocks [0:60] + 12 scalar cues [60:72]
#   wide_ctx    : 36 dims  = 3*12 PC blocks (±1 bar, ±2 bars, ±12 bars)
#   fine_melody : 48 dims  = 3*12 PC blocks (beat-1/3 anchor, prev-slot strong, next-slot strong) + 12 scalar cues
V4_FULL_FEAT_DIM = 72 + 36 + 48  # 156 dims
# Ordered layout inside the 156-dim vector:
#   [0:12]    base: strong-beat PC (beats 1/3 + 2/4)
#   [12:24]   base: sustained/long note PC (dur >= 4)
#   [24:36]   base: short/passing offbeat PC (dur <= 2 or offbeat)
#   [36:48]   base: local ±4-bar PC
#   [48:60]   base: global song PC
#   [60:72]   wide_ctx: ±1-bar (±2-slot) PC
#   [72:84]   wide_ctx: ±2-bar (±4-slot) PC
#   [84:96]   wide_ctx: ±12-bar (±24-slot) section-level PC
#   [96:108]  fine_melody: strict step-0 (beat 1 / beat 3) anchor PC
#   [108:120] fine_melody: previous-slot strong-beat PC
#   [120:132] fine_melody: next-slot strong-beat PC
#   [132:144] base: 12 scalar metric/rhythmic cues
#   [144:156] fine_melody: 12 scalar repeat/modulation/contour/register/phrase cues
N_PC_BLOCKS_ALL = 11  # 11 * 12 = 132 PC dims + 24 scalar dims = 156


FEATURE_MODES = {
    "v3": (list(range(0, 60)), list(range(132, 144))),                      # 5 PC blocks + 12 scalars = 72
    "wide_ctx": (list(range(0, 96)), list(range(132, 144))),                # 8 PC blocks + 12 scalars = 108
    "wide_fine": (list(range(0, 132)), list(range(132, 156))),              # 11 PC blocks + 24 scalars = 156
}


def slice_feature_mode(full_feats: np.ndarray | torch.Tensor, mode: str):
    """Select exact feature subset (PC blocks first, then scalar cues) for a given ablation mode."""
    pc_idx, sc_idx = FEATURE_MODES[mode]
    idx = pc_idx + sc_idx
    return full_feats[..., idx]


def mode_dims(mode: str) -> tuple[int, int]:
    """Return (n_pc_blocks, n_scalars) for a feature mode."""
    pc_idx, sc_idx = FEATURE_MODES[mode]
    return len(pc_idx) // 12, len(sc_idx)


def extract_lead_v4_full_features(lead: list[tuple[int, int, int]], bars: int) -> np.ndarray:
    """Extract [n_slots, 156] strictly melody-only features (11 PC blocks + 24 transposition-invariant scalars)."""
    n_slots = max(1, int(bars) * 2)
    base = extract_lead_slot_features(lead, bars)  # [T, 72]

    raw_pc = np.zeros((n_slots, 12), dtype=np.float32)
    step0_pc = np.zeros((n_slots, 12), dtype=np.float32)
    slot_pitches: list[list[tuple[int, int, int]]] = [[] for _ in range(n_slots)]

    max_step = n_slots * STEPS
    all_pitches = []
    for pos, pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0 = max(0, int(pos))
        p1 = min(max_step, int(pos + dur))
        pc = int(pitch) % 12
        all_pitches.append(float(pitch))
        s0 = p0 // STEPS
        s1 = (p1 - 1) // STEPS
        for sl in range(s0, s1 + 1):
            sl_start = sl * STEPS
            sl_end = sl_start + STEPS
            a, b = max(p0, sl_start), min(p1, sl_end)
            ov = b - a
            if ov <= 0:
                continue
            raw_pc[sl, pc] += ov
            slot_pitches[sl].append((a, int(pitch), ov))
            if a <= sl_start < b:
                step0_pc[sl, pc] += 1.0 + (0.5 if dur >= 4 else 0.0)

    def _norm(arr: np.ndarray) -> np.ndarray:
        s = arr.sum(axis=-1, keepdims=True)
        return np.where(s > 1e-6, arr / np.maximum(s, 1e-6), 0.0)

    def _win_hist(radius: int) -> np.ndarray:
        csum = np.vstack([np.zeros((1, 12), dtype=np.float32), np.cumsum(raw_pc, axis=0)])
        idx = np.arange(n_slots)
        lo = np.maximum(0, idx - radius)
        hi = np.minimum(n_slots, idx + radius + 1)
        return _norm(csum[hi] - csum[lo])

    out = np.zeros((n_slots, V4_FULL_FEAT_DIM), dtype=np.float32)
    # [0:60] base_v3 5 PC blocks
    out[:, 0:60] = base[:, 0:60]
    # [60:96] wide_ctx: ±1 bar (±2 slots), ±2 bars (±4 slots), ±12 bars (±24 slots)
    out[:, 60:72] = _win_hist(2)
    out[:, 72:84] = _win_hist(4)
    out[:, 84:96] = _win_hist(24)
    # [96:132] fine_melody PC blocks: beat-1/3 step-0 anchor, prev-slot strong, next-slot strong
    out[:, 96:108] = _norm(step0_pc)
    out[1:, 108:120] = base[:-1, 0:12]
    out[:-1, 120:132] = base[1:, 0:12]
    # [132:144] base_v3 12 scalar cues
    out[:, 132:144] = base[:, 60:72]

    # [144:156] fine_melody 12 transposition-invariant scalar cues
    raw_norm = _norm(raw_pc)
    raw_l2 = np.linalg.norm(raw_pc, axis=-1, keepdims=True)
    raw_unit = np.where(raw_l2 > 1e-6, raw_pc / np.maximum(raw_l2, 1e-6), 0.0)

    # 144: pc_repeat_prev, 145: pc_repeat_next, 146: pc_repeat_4bar_or_2bar
    out[1:, 144] = (raw_unit[1:] * raw_unit[:-1]).sum(axis=-1)
    out[:-1, 145] = (raw_unit[:-1] * raw_unit[1:]).sum(axis=-1)
    for t in range(n_slots):
        sims = []
        for lag in (4, 8, 16):
            if t - lag >= 0:
                sims.append(float(np.dot(raw_unit[t], raw_unit[t - lag])))
            if t + lag < n_slots:
                sims.append(float(np.dot(raw_unit[t], raw_unit[t + lag])))
        out[t, 146] = max(sims) if sims else 0.0

    # 147: local (±4 bar) vs global key L1 divergence (modulation indicator)
    out[:, 147] = 0.5 * np.abs(base[:, 36:48] - base[:, 48:60]).sum(axis=-1)
    # 148: left 4-bar vs right 4-bar L1 divergence (section / tonal boundary detector!)
    csum = np.vstack([np.zeros((1, 12), dtype=np.float32), np.cumsum(raw_pc, axis=0)])
    for t in range(n_slots):
        left = csum[t] - csum[max(0, t - 8)]
        right = csum[min(n_slots, t + 8)] - csum[t]
        ls, rs = float(left.sum()), float(right.sum())
        if ls > 1e-5 and rs > 1e-5:
            out[t, 148] = 0.5 * float(np.abs(left / ls - right / rs).sum())

    # 149: relative register, 150: slot pitch range, 151: contour_prev, 152: contour_next
    song_mean_p = float(np.mean(all_pitches)) if all_pitches else 64.0
    first_p = np.full(n_slots, np.nan, dtype=np.float32)
    last_p = np.full(n_slots, np.nan, dtype=np.float32)
    for t in range(n_slots):
        evs = sorted(slot_pitches[t])
        if evs:
            ps = [p for _, p, _ in evs]
            ws = [w for _, _, w in evs]
            mean_p = float(np.average(ps, weights=ws))
            out[t, 149] = float(np.clip((mean_p - song_mean_p) / 12.0, -2.0, 2.0))
            out[t, 150] = float(np.clip((max(ps) - min(ps)) / 12.0, 0.0, 2.0))
            first_p[t] = float(ps[0])
            last_p[t] = float(ps[-1])
    for t in range(n_slots):
        if t > 0 and not np.isnan(first_p[t]) and not np.isnan(last_p[t - 1]):
            out[t, 151] = float(np.clip((first_p[t] - last_p[t - 1]) / 12.0, -2.0, 2.0))
        if t + 1 < n_slots and not np.isnan(last_p[t]) and not np.isnan(first_p[t + 1]):
            out[t, 152] = float(np.clip((first_p[t + 1] - last_p[t]) / 12.0, -2.0, 2.0))

    # 153: is_phrase_start (dense after sparse), 154: is_phrase_end (dense before sparse/long), 155: song progress
    cov = base[:, 66]
    for t in range(n_slots):
        out[t, 153] = 1.0 if (cov[t] > 0.25 and (t == 0 or cov[t - 1] <= 0.25)) else 0.0
        out[t, 154] = 1.0 if (cov[t] > 0.25 and (t + 1 == n_slots or cov[t + 1] <= 0.25)) else 0.0
    out[:, 155] = np.linspace(0.0, 1.0, n_slots, dtype=np.float32) if n_slots > 1 else 0.0
    return out


def transpose_mode_features(x: torch.Tensor, shift: int, n_pc_blocks: int) -> torch.Tensor:
    """Exact pitch transposition by `shift` semitones across all `n_pc_blocks` 12-dim PC views."""
    if shift % 12 == 0:
        return x
    parts = [x[..., 12 * i : 12 * (i + 1)].roll(shift, dims=-1) for i in range(n_pc_blocks)]
    parts.append(x[..., 12 * n_pc_blocks :])
    return torch.cat(parts, dim=-1)


class HybridContextHarmonyNet(nn.Module):
    """Direction A (non-equivariant hybrid): Multi-scale Conv + 2-layer BiGRU + Full-Song Self-Attention
    + Relative-Pitch Scorer + Rich Pairwise Boundary Change Head.

    Allows every slot to attend directly across repeating 8/16-bar phrases and distant cadences.
    """

    def __init__(
        self,
        n_pc_blocks: int,
        n_scalars: int,
        *,
        hidden: int = 192,
        num_gru_layers: int = 2,
        num_attn_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.25,
        decoupled_heads: bool = False,
    ):
        super().__init__()
        self.n_pc_blocks = n_pc_blocks
        self.n_scalars = n_scalars
        self.in_dim = 12 * n_pc_blocks + n_scalars
        self.hidden = hidden
        self.num_gru_layers = num_gru_layers
        self.num_attn_layers = num_attn_layers
        self.n_heads = n_heads
        self.decoupled_heads = decoupled_heads

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv_k3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.conv_d2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.conv_d4 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4)
        self.conv_norm = nn.LayerNorm(hidden)

        self.gru = nn.GRU(
            hidden, hidden // 2, num_layers=num_gru_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.gru_norm = nn.LayerNorm(hidden)

        if num_attn_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 3,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.attn = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers, enable_nested_tensor=False)
            self.attn_norm = nn.LayerNorm(hidden)
        else:
            self.attn = None

        self.drop = nn.Dropout(dropout)

        # Relative-pitch scorer rotating ALL n_pc_blocks relative to each candidate root r=0..11
        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)
        self.rel_scorer = nn.Sequential(
            nn.Linear(self.in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),  # [root_bias, maj_bias, min_bias]
        )

        self.root_head = nn.Linear(hidden, 12)
        self.qual_head = nn.Linear(hidden, 24)
        # Rich pairwise chord-change boundary head (uses h[t], h[t-1], |h[t]-h[t-1]|, and feature delta!)
        self.boundary_head = nn.Sequential(
            nn.Linear(hidden * 3 + self.in_dim, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # x: [B, T, in_dim], key_padding_mask: [B, T] bool (True = padded slot)
        h0 = self.in_proj(x)
        ht = h0.transpose(1, 2)
        hc = F.gelu(self.conv_k3(ht)) + F.gelu(self.conv_d2(ht)) + F.gelu(self.conv_d4(ht))
        h = self.conv_norm(h0 + hc.transpose(1, 2))
        h_gru, _ = self.gru(h)
        h = self.gru_norm(h + h_gru)
        if self.attn is not None:
            h_att = self.attn(h, src_key_padding_mask=key_padding_mask)
            h = self.attn_norm(h + h_att)
        h = self.drop(h)

        # Relative-pitch residual across all n_pc_blocks
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(self.n_pc_blocks)]
        non_pc = x[..., 12 * self.n_pc_blocks :].unsqueeze(-2).expand(*x.shape[:-1], 12, self.n_scalars)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)
        rel_out = self.rel_scorer(rel_in)  # [B, T, 12, 3]

        root_logits = self.root_head(h) + rel_out[..., 0]  # [B, T, 12]
        qual_logits_2 = self.qual_head(h).unflatten(-1, (12, 2)) + rel_out[..., 1:3]  # [B, T, 12, 2]
        if self.decoupled_heads:
            # Explicit log P(root) + log P(quality | root) factorization!
            chord24_logits = (F.log_softmax(root_logits, dim=-1).unsqueeze(-1) + F.log_softmax(qual_logits_2, dim=-1)).flatten(-2)
        else:
            chord24_logits = (root_logits.unsqueeze(-1) + qual_logits_2).flatten(-2)

        # Pairwise boundary features: [h_t, h_{t-1}, |h_t - h_{t-1}|, |x_t - x_{t-1}|]
        h_prev = torch.cat([h[:, :1, :], h[:, :-1, :]], dim=1)
        x_prev = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        b_in = torch.cat([h, h_prev, (h - h_prev).abs(), (x - x_prev).abs()], dim=-1)
        change_logits = self.boundary_head(b_in).squeeze(-1)  # [B, T]

        return {
            "root_logits": root_logits,
            "qual_logits": qual_logits_2,   # [B, T, 12, 2]
            "chord24_logits": chord24_logits,
            "change_logits": change_logits,
        }


class EquivariantLeadHarmonyNet(nn.Module):
    """Direction A (True C12 Pitch-Equivariant Architecture):
    Every candidate root r in 0..11 is processed by the EXACT same shared temporal & harmonic weights!
    - Input rotates all n_pc_blocks relative to root r -> [B, 12, T, in_dim]
    - Shared temporal BiGRU + Full-Song Self-Attention processes all 12 root hypotheses identically
    - Circular pitch-interval mixing (Conv1d over the 12 roots with circular padding) lets every root r
      exchange information with its 5th (r+7), 4th (r+5), rel-minor (r+9), rel-major (r+3), etc.
    Guaranteed 100% exact C12 transposition equivariance by architectural construction!
    """

    def __init__(
        self,
        n_pc_blocks: int,
        n_scalars: int,
        *,
        d_root: int = 64,
        num_gru_layers: int = 2,
        num_attn_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.25,
        decoupled_heads: bool = False,
    ):
        super().__init__()
        self.n_pc_blocks = n_pc_blocks
        self.n_scalars = n_scalars
        self.in_dim = 12 * n_pc_blocks + n_scalars
        self.d_root = d_root
        self.num_gru_layers = num_gru_layers
        self.num_attn_layers = num_attn_layers
        self.n_heads = n_heads
        self.decoupled_heads = decoupled_heads

        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Circular interval mixing layer 1 (across 12 pitch classes at each slot t)
        self.circ_mix1 = nn.Linear(d_root * 12, d_root)  # applied via circular roll for exact C12 equivariance!
        self.circ_norm1 = nn.LayerNorm(d_root)

        # Shared temporal BiGRU across all 12 roots
        self.gru = nn.GRU(
            d_root, d_root // 2, num_layers=num_gru_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.gru_norm = nn.LayerNorm(d_root)

        # Circular interval mixing layer 2 (lets temporal root hypotheses resolve I/vi/IV/V conflicts!)
        self.circ_mix2 = nn.Linear(d_root * 12, d_root)
        self.circ_norm2 = nn.LayerNorm(d_root)

        # Shared full-song self-attention across repeating phrases (per root, 100% C12-equivariant!)
        if num_attn_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_root, nhead=n_heads, dim_feedforward=d_root * 3,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.attn = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers, enable_nested_tensor=False)
            self.attn_norm = nn.LayerNorm(d_root)
        else:
            self.attn = None

        # Final circular interval competition layer
        self.circ_mix3 = nn.Linear(d_root * 12, d_root)
        self.circ_norm3 = nn.LayerNorm(d_root)
        self.drop = nn.Dropout(dropout)

        # Shared per-root output head -> [root_score, maj_score, min_score]
        self.root_out = nn.Linear(d_root, 1)
        self.qual_out = nn.Linear(d_root, 2)
        # Permutation-invariant (max + mean over 12 roots) boundary head -> 100% transposition-invariant!
        self.boundary_head = nn.Sequential(
            nn.Linear(d_root * 4 + n_scalars, d_root),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_root, 1),
        )

    def _circular_interval_mix(self, h: torch.Tensor, linear: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        # h: [B, T, 12, D] -> gather circular shifts [B, T, 12_r, 12_iv, D] -> [B, T, 12_r, 12*D]
        b, t, _, d = h.shape
        gathered = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * d)
        return norm(h + F.gelu(linear(gathered)))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(self.n_pc_blocks)]
        non_pc = x[..., 12 * self.n_pc_blocks :].unsqueeze(-2).expand(b, t, 12, self.n_scalars)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)  # [B, T, 12, in_dim]

        h = self.in_proj(rel_in)  # [B, T, 12, D]
        h = self._circular_interval_mix(h, self.circ_mix1, self.circ_norm1)

        # Temporal BiGRU independently along T for each root (exact C12 equivariance!)
        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_gru, _ = self.gru(h_bt)
        h = self.gru_norm(h + h_gru.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h = self._circular_interval_mix(h, self.circ_mix2, self.circ_norm2)

        if self.attn is not None:
            h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
            kpm = key_padding_mask.unsqueeze(1).expand(b, 12, t).reshape(b * 12, t) if key_padding_mask is not None else None
            h_att = self.attn(h_bt, src_key_padding_mask=kpm)
            h = self.attn_norm(h + h_att.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
            h = self._circular_interval_mix(h, self.circ_mix3, self.circ_norm3)

        h = self.drop(h)
        root_logits = self.root_out(h).squeeze(-1)  # [B, T, 12]
        qual_logits_2 = self.qual_out(h)            # [B, T, 12, 2]
        if self.decoupled_heads:
            chord24_logits = (F.log_softmax(root_logits, dim=-1).unsqueeze(-1) + F.log_softmax(qual_logits_2, dim=-1)).flatten(-2)
        else:
            chord24_logits = (root_logits.unsqueeze(-1) + qual_logits_2).flatten(-2)

        # Transposition-invariant boundary representation: mean & max over 12 roots of h and |h_t - h_{t-1}|
        h_prev = torch.cat([h[:, :1], h[:, :-1]], dim=1)
        dh = (h - h_prev).abs()
        b_feat = torch.cat([
            h.mean(dim=2),
            h.max(dim=2).values,
            dh.mean(dim=2),
            dh.max(dim=2).values,
            x[..., 12 * self.n_pc_blocks :],
        ], dim=-1)
        change_logits = self.boundary_head(b_feat).squeeze(-1)

        return {
            "root_logits": root_logits,
            "qual_logits": qual_logits_2,
            "chord24_logits": chord24_logits,
            "change_logits": change_logits,
        }


def boundary_guided_rerank(
    logp24: np.ndarray,
    p_change: np.ndarray,
    *,
    margin_thr: float = 0.65,
    stay_thr: float = 0.30,
    chg_thr: float = 0.70,
    stay_boost: float = 0.35,
    chg_boost: float = 0.35,
) -> np.ndarray:
    """Direction B: Close-margin boundary-guided chord sequence re-ranker.

    ONLY adjusts slots where the top-2 chord candidates are close (logp_top1 - logp_top2 <= margin_thr):
      - If p_change[t] <= stay_thr and prev_chord is within margin_thr of top1, add stay_boost to prev_chord
        (suppresses false-alarm flickers without over-smoothing real changes).
      - If p_change[t] >= chg_thr and top1 == prev_chord while best non-prev candidate is within margin_thr,
        add chg_boost to non-prev candidates (rescues missed chord changes at melody boundaries!).
    """
    n_slots = len(logp24)
    path = np.zeros(n_slots, dtype=np.int64)
    path[0] = int(logp24[0].argmax())

    for t in range(1, n_slots):
        scores = logp24[t].copy()
        prev = int(path[t - 1])
        top2 = np.argpartition(-scores, 2)[:2]
        top2 = top2[np.argsort(-scores[top2])]
        best1, best2 = int(top2[0]), int(top2[1])
        margin = float(scores[best1] - scores[best2])
        pc = float(p_change[t])

        if pc <= stay_thr and best1 != prev:
            gap_prev = float(scores[best1] - scores[prev])
            if gap_prev <= margin_thr:
                # Smoothly scaled stay boost strongest when p_change is near 0
                scale = (stay_thr - pc) / max(stay_thr, 1e-4)
                if gap_prev <= stay_boost * scale:
                    path[t] = prev
                    continue
        elif pc >= chg_thr and best1 == prev:
            # Find best alternative chord != prev
            if margin <= margin_thr:
                scale = (pc - chg_thr) / max(1.0 - chg_thr, 1e-4)
                if margin <= chg_boost * scale:
                    path[t] = best2
                    continue
        path[t] = best1
    return path


def save_v4_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    arch: str,
    feature_mode: str,
    arch_kwargs: dict,
    rerank_cfg: dict | None = None,
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "format": "lead_harmony_v4",
        "arch": arch,
        "feature_mode": feature_mode,
        "arch_kwargs": arch_kwargs,
        "rerank_cfg": rerank_cfg,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_v4_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    arch = blob["arch"]
    kw = {**blob["arch_kwargs"], "dropout": 0.0}
    if arch == "equivariant":
        model = EquivariantLeadHarmonyNet(**kw)
    elif arch == "hybrid":
        model = HybridContextHarmonyNet(**kw)
    else:
        raise ValueError(f"Unknown v4 arch: {arch}")
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


@torch.inference_mode()
def predict_v4_harmony_36(
    lead: list[tuple[int, int, int]],
    bars: int,
    model: nn.Module,
    blob: dict,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict [2*bars] 36-class planner chord sequence strictly from melody notes using a v4 checkpoint."""
    full_f = extract_lead_v4_full_features(lead, bars)
    feats = slice_feature_mode(full_f, blob["feature_mode"])
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
    out = model(x)
    logp24 = F.log_softmax(out["chord24_logits"][0], dim=-1).cpu().numpy()
    rcfg = blob.get("rerank_cfg")
    if rcfg is not None:
        p_chg = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
        path24 = boundary_guided_rerank(logp24, p_chg, **rcfg)
    else:
        path24 = logp24.argmax(axis=-1)
    return chord24_to_36(path24)
