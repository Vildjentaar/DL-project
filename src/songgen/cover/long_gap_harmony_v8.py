"""Long-Gap Phrase-Bridge Top-3 Reranker (`LongGapPhraseBridgeNet`, Stage 3 of arrangement_nightly_v2).

Targets long instrumental gaps (4+ bar silences = ~90% of all full-bar silent slots in POP909)
while preserving V4 bit-for-bit on every non-silent slot (including active bars, carryover bars,
and single half-bar breaths).

Key innovations over V7 (`SilentBarTop3RerankerNet`):
1. Phase-aligned 4-bar (`bar % 4, slot % 2`) and 8-bar (`bar % 8, slot % 2`) active-phrase
   harmonic templates aggregated from the song's own confidence-weighted active V4 predictions.
2. Nearest complete active 4-bar phrase BEFORE and AFTER each silent gap aligned by exact phase
   `(bar % 4, slot % 2)` — unlike fixed offsets `t ± 2/8/16` which land inside long 8-bar silences!
3. Boundary melody cadence/entry chord-tone compatibility (`C12`-invariant relative pitch-class match
   with the 2 bars immediately before and 2 bars immediately after the gap + song melody key profile).
4. Active-phrase change-rate prior at `(bar % 4, slot % 2)` + 2-layer BiGRU + Self-Attention across
   the entire silent span + chord-change auxiliary head to prevent single-chord hold collapse!

Strictly melody-only: NEVER uses bass, backing tracks, reference chords, or reference key.
100% C12-transposition-invariant by architectural construction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import STEPS
from .silent_reranker_v7 import SILENT_RERANK_FEAT_DIM, _one_hot_12, extract_silent_top3_spans

LONG_GAP_EXTRA_DIM = 52
LONG_GAP_FEAT_DIM = SILENT_RERANK_FEAT_DIM + LONG_GAP_EXTRA_DIM  # 114 + 52 = 166


def _chord_tone_compat(cand24: int, pc_hist: np.ndarray) -> tuple[float, float]:
    """Return (triad_mass, root_mass) of pitch-class histogram `pc_hist[12]` for chord24 (C12-invariant!)."""
    r = int(cand24) // 2
    q = int(cand24) % 2
    third = (r + (4 if q == 0 else 3)) % 12
    fifth = (r + 7) % 12
    triad = float(pc_hist[r] + pc_hist[third] + pc_hist[fifth])
    return triad, float(pc_hist[r])


def _melody_raw_pc_slots(lead: list[tuple[int, int, int]], n_slots: int) -> np.ndarray:
    raw_pc = np.zeros((n_slots, 12), dtype=np.float32)
    max_step = n_slots * STEPS
    for pos, pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0 = max(0, int(pos))
        p1 = min(max_step, int(pos + dur))
        pc = int(pitch) % 12
        for sl in range(p0 // STEPS, (p1 - 1) // STEPS + 1):
            ov = min(p1, (sl + 1) * STEPS) - max(p0, sl * STEPS)
            if ov > 0:
                raw_pc[sl, pc] += float(ov)
    return raw_pc


def _norm_pc(v: np.ndarray) -> np.ndarray:
    s = float(v.sum())
    return (v / s).astype(np.float32) if s > 1e-6 else np.zeros(12, dtype=np.float32)


def extract_long_gap_top3_spans(
    logp: np.ndarray,
    locked: np.ndarray,
    pchg: np.ndarray,
    active_steps: np.ndarray,
    silent_mask: np.ndarray,
    lead: list[tuple[int, int, int]],
) -> list[dict]:
    """Extract contiguous full-bar silent spans with [L, 3, 166] C12-invariant phrase-bridge features."""
    base_spans = extract_silent_top3_spans(logp, locked, pchg, active_steps, silent_mask)
    if not base_spans:
        return []

    n_slots = int(logp.shape[0])
    probs = np.exp(logp)  # [T, 24]
    conf = probs.max(axis=-1)  # [T]
    act_mask = (~silent_mask) & (active_steps > 1e-6)
    raw_pc = _melody_raw_pc_slots(lead, n_slots)
    song_mel_pc = _norm_pc(raw_pc.sum(axis=0))

    # 1. Song-wide confidence-weighted active-slot phase templates for 4-bar (8 phases) and 8-bar (16 phases)
    tpl4 = np.zeros((8, 24), dtype=np.float32)
    tpl4_w = np.zeros(8, dtype=np.float32)
    tpl4_chg = np.zeros(8, dtype=np.float32)
    tpl8 = np.zeros((16, 24), dtype=np.float32)
    tpl8_w = np.zeros(16, dtype=np.float32)

    for sl in range(n_slots):
        if not act_mask[sl]:
            continue
        w = float(conf[sl])
        p4 = sl % 8
        p8 = sl % 16
        tpl4[p4] += w * probs[sl]
        tpl4_w[p4] += w
        tpl4_chg[p4] += w * float(pchg[sl])
        tpl8[p8] += w * probs[sl]
        tpl8_w[p8] += w

    for p4 in range(8):
        if tpl4_w[p4] > 1e-6:
            tpl4[p4] /= tpl4_w[p4]
            tpl4_chg[p4] /= tpl4_w[p4]
    for p8 in range(16):
        if tpl8_w[p8] > 1e-6:
            tpl8[p8] /= tpl8_w[p8]

    # Index active slots by phase `sl % 8` for fast lookup of nearest pre-gap & post-gap matching phase!
    act_by_p4: dict[int, np.ndarray] = {
        p4: np.array([sl for sl in range(n_slots) if act_mask[sl] and (sl % 8) == p4], dtype=np.int64)
        for p4 in range(8)
    }

    out_spans: list[dict] = []
    for sp in base_spans:
        slots = sp["slots"]
        cands = sp["candidates"]
        L = len(slots)
        s0, s1 = int(slots[0]), int(slots[-1]) + 1
        bars_len = L // 2

        # Boundary melody histograms (strictly 2 bars = 4 slots before s0 and 2 bars after s1)
        pre_mel = _norm_pc(raw_pc[max(0, s0 - 4) : s0].sum(axis=0)) if s0 > 0 else np.zeros(12, dtype=np.float32)
        post_mel = _norm_pc(raw_pc[s1 : min(n_slots, s1 + 4)].sum(axis=0)) if s1 < n_slots else np.zeros(12, dtype=np.float32)

        extra = np.zeros((L, 3, LONG_GAP_EXTRA_DIM), dtype=np.float32)
        for i, sl in enumerate(slots):
            sl_i = int(sl)
            p4 = sl_i % 8
            p8 = sl_i % 16
            t4 = tpl4[p4]
            t8 = tpl8[p8]
            has_t4 = 1.0 if tpl4_w[p4] > 1e-6 else 0.0
            has_t8 = 1.0 if tpl8_w[p8] > 1e-6 else 0.0
            t4_mode = int(np.argmax(t4)) if has_t4 else -1
            t8_mode = int(np.argmax(t8)) if has_t8 else -1
            t4_order = np.argsort(-t4) if has_t4 else np.arange(24)
            t8_order = np.argsort(-t8) if has_t8 else np.arange(24)
            t4_rank = {int(c): r for r, c in enumerate(t4_order)}
            t8_rank = {int(c): r for r, c in enumerate(t8_order)}

            # Nearest active slot with the EXACT SAME 4-bar phase (`p4`) strictly before s0 and at/after s1!
            p4_arr = act_by_p4[p4]
            idx_l = int(np.searchsorted(p4_arr, s0, side="left")) - 1
            idx_r = int(np.searchsorted(p4_arr, s1, side="left"))
            pre_p4_sl = int(p4_arr[idx_l]) if idx_l >= 0 else -1
            post_p4_sl = int(p4_arr[idx_r]) if idx_r < len(p4_arr) else -1

            # 4d gap-length slice & phase-change prior
            g_slice = np.array([
                1.0 if bars_len == 1 else 0.0,
                1.0 if (2 <= bars_len <= 3) else 0.0,
                1.0 if bars_len >= 4 else 0.0,
                float(tpl4_chg[p4]),
            ], dtype=np.float32)

            for k in range(3):
                ck = int(cands[i, k])
                rk, qk = ck // 2, ck % 2

                # 16d: 4-bar active phase template
                f4 = np.zeros(16, dtype=np.float32)
                if has_t4:
                    f4[0] = float(t4[ck])
                    f4[1] = 1.0 - (t4_rank[ck] / 23.0)
                    f4[2] = 1.0 if ck == t4_mode else 0.0
                    f4[3] = float(t4[t4_mode])
                    f4[4:16] = _one_hot_12((rk - (t4_mode // 2)) % 12)

                # 16d: 8-bar active phase template
                f8 = np.zeros(16, dtype=np.float32)
                if has_t8:
                    f8[0] = float(t8[ck])
                    f8[1] = 1.0 - (t8_rank[ck] / 23.0)
                    f8[2] = 1.0 if ck == t8_mode else 0.0
                    f8[3] = float(t8[t8_mode])
                    f8[4:16] = _one_hot_12((rk - (t8_mode // 2)) % 12)

                # 8d: Nearest pre-gap & post-gap matching-phase active slots!
                f_nb = np.zeros(8, dtype=np.float32)
                if pre_p4_sl >= 0:
                    f_nb[0] = float(probs[pre_p4_sl, ck])
                    f_nb[1] = 1.0 if int(locked[pre_p4_sl]) == ck else 0.0
                    f_nb[2] = 1.0 if (int(locked[pre_p4_sl]) // 2) == rk else 0.0
                    f_nb[3] = float(conf[pre_p4_sl])
                if post_p4_sl >= 0:
                    f_nb[4] = float(probs[post_p4_sl, ck])
                    f_nb[5] = 1.0 if int(locked[post_p4_sl]) == ck else 0.0
                    f_nb[6] = 1.0 if (int(locked[post_p4_sl]) // 2) == rk else 0.0
                    f_nb[7] = float(conf[post_p4_sl])

                # 8d: Boundary melody cadence/entry & global song melody compatibility
                pre_tri, pre_r = _chord_tone_compat(ck, pre_mel)
                post_tri, post_r = _chord_tone_compat(ck, post_mel)
                song_tri, song_r = _chord_tone_compat(ck, song_mel_pc)
                f_mel = np.array([
                    pre_tri, pre_r, post_tri, post_r, song_tri, song_r,
                    1.0 if (pre_p4_sl >= 0 and post_p4_sl >= 0 and int(locked[pre_p4_sl]) == int(locked[post_p4_sl]) == ck) else 0.0,
                    float(abs(pre_tri - post_tri)),
                ], dtype=np.float32)

                extra[i, k] = np.concatenate([f4, f8, f_nb, f_mel, g_slice])

        out_spans.append({
            **sp,
            "bars_len": bars_len,
            "features": np.concatenate([sp["features"], extra], axis=-1).astype(np.float32),
        })
    return out_spans


class LongGapPhraseBridgeNet(nn.Module):
    """Shared-weight top-3 candidate scorer with 2-layer BiGRU + span Self-Attention + chord-change aux head."""

    def __init__(
        self,
        in_dim: int = LONG_GAP_FEAT_DIM,
        d_model: int = 64,
        dropout: float = 0.25,
        n_heads: int = 4,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model

        self.in_mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cand_mix1 = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.span_gru = nn.GRU(
            d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.gru_norm = nn.LayerNorm(d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.span_attn = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        self.attn_norm = nn.LayerNorm(d_model)
        self.cand_mix2 = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.score_head = nn.Linear(d_model, 1)
        self.v4_scale = nn.Parameter(torch.tensor(1.0))
        self.change_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _mix_cands(self, h: torch.Tensor, layer: nn.Module) -> torch.Tensor:
        hm = h.mean(dim=2, keepdim=True)
        hx = h.max(dim=2, keepdim=True).values
        return h + layer(torch.cat([h, h - hm, h - hx], dim=-1))

    def forward(self, x: torch.Tensor, v4_rel_logp: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: [B, L, 3, F], v4_rel_logp: [B, L, 3]
        b, l, k, _ = x.shape
        h = self.in_mlp(x)
        h = self._mix_cands(h, self.cand_mix1)

        h_seq = h.permute(0, 2, 1, 3).reshape(b * k, l, self.d_model)
        h_g, _ = self.span_gru(h_seq)
        h_seq = self.gru_norm(h_seq + h_g)
        h_a = self.span_attn(h_seq)
        h_seq = self.attn_norm(h_seq + h_a)
        h = h_seq.reshape(b, k, l, self.d_model).permute(0, 2, 1, 3)
        h = self._mix_cands(h, self.cand_mix2)

        rank_logits = self.v4_scale * v4_rel_logp + self.score_head(h).squeeze(-1)
        h_mean = h.mean(dim=2)
        h_max = h.max(dim=2).values
        h_prev = torch.cat([h_mean[:, :1, :], h_mean[:, :-1, :]], dim=1)
        chg_logits = self.change_head(torch.cat([h_mean, h_max, (h_mean - h_prev).abs()], dim=-1)).squeeze(-1)
        return {"rank_logits": rank_logits, "change_logits": chg_logits}


def save_long_gap_checkpoint(path: Path, model: LongGapPhraseBridgeNet, *, margin_tau: float, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "LongGapPhraseBridgeNet",
        "arch_kwargs": {"in_dim": model.in_dim, "d_model": model.d_model, "dropout": 0.0, "n_heads": 4},
        "margin_tau": float(margin_tau),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }, path)


def load_long_gap_checkpoint(path: Path) -> tuple[LongGapPhraseBridgeNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = LongGapPhraseBridgeNet(**blob["arch_kwargs"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob
