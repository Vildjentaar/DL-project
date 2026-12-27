"""BandPlannerV2: C12-equivariant multi-scale harmony branch + hierarchical 128-step coupled groove decoder.

100% drop-in API compatible with `BandPlanner`:
  forward(x: [B, 16, 20], style: [B] | None) -> (chord_logits: [B, 16, 36], groove_logits: [B, 16, 5, 8])

Key architectural upgrades over legacy `BandPlanner`:
1. True C12 pitch-equivariant harmony backbone (exact circular interval mixing across all 12 candidate roots,
   multi-scale local/bar/phrase pitch-class context, BiGRU + full-window Self-Attention).
2. Pitch-invariant harmonic-change & rhythmic summary fed into a 128-step (sixteenth-note) hierarchical groove
   decoder with multi-scale dilated convolutions (k=3, d=1,2,4) + 2-layer BiGRU + step/bar phase embeddings.
3. Two-stage coupled cross-role groove refinement (`bass, guitar, kick, snare, hi_hat` mutually condition on
   each other's initial step probabilities so guitar-bass-kick lock and snare backbeat are learned jointly).
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import FEATURES, SLOTS, STEPS, STYLES


class BandPlannerV2(nn.Module):
    def __init__(
        self,
        *,
        d_root: int = 48,
        d_step: int = 128,
        dropout: float = 0.20,
        conditioned: bool = True,
        use_slot_attn: bool = False,
    ):
        super().__init__()
        self.d_root = int(d_root)
        self.d_step = int(d_step)
        self.dropout = float(dropout)
        self.conditioned = bool(conditioned)
        self.use_slot_attn = bool(use_slot_attn)

        # Circular shift table: rel_idx[r, k] = (r + k) % 12
        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        # Register fixed slot metric cues [16, 6]
        slot_idx = torch.arange(SLOTS, dtype=torch.float32)
        metric = torch.stack([
            (slot_idx % 2 == 0).float(),                     # is_bar_start
            (slot_idx % 4 == 0).float(),                     # is_2bar_start
            (slot_idx % 8 == 0).float(),                     # is_4bar_start
            torch.sin(2.0 * math.pi * slot_idx / 8.0),       # 4-bar phrase sin
            torch.cos(2.0 * math.pi * slot_idx / 8.0),       # 4-bar phrase cos
            slot_idx / float(SLOTS - 1),                     # window progress
        ], dim=-1)  # [16, 6]
        self.register_buffer("slot_metric", metric)

        # ---- 1. C12-Equivariant Harmony Branch ----
        # Per-root input: 4 rotated PC blocks (cur, ±1-slot, ±2-slot, global phrase) = 48
        #                 + 8 onset steps + 3 density/change scalars + 6 slot metric cues = 65
        self.harm_in_dim = 4 * 12 + 8 + 3 + 6
        self.harm_in = nn.Sequential(
            nn.Linear(self.harm_in_dim, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.circ1 = nn.Linear(d_root * 12, d_root)
        self.cnorm1 = nn.LayerNorm(d_root)
        self.harm_gru = nn.GRU(
            d_root, d_root // 2, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.hnorm_gru = nn.LayerNorm(d_root)
        self.circ2 = nn.Linear(d_root * 12, d_root)
        self.cnorm2 = nn.LayerNorm(d_root)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_root, nhead=4, dim_feedforward=d_root * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.harm_attn = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.hnorm_attn = nn.LayerNorm(d_root)
        self.circ3 = nn.Linear(d_root * 12, d_root)
        self.cnorm3 = nn.LayerNorm(d_root)
        self.harm_drop = nn.Dropout(dropout)
        # Predict (major, minor, power) per candidate root -> [B, 16, 12, 3] -> [B, 16, 36]
        self.chord_out = nn.Linear(d_root, 3)

        # ---- 2. Hierarchical 128-Step Coupled Groove Decoder ----
        # Pitch-invariant slot context projected to step dimension:
        #   [mean_root(d_root), max_root(d_root), chord_entropy(1), chord_change_prob(1),
        #    slot_density(1), has_melody(1), slot_metric(6)]
        slot_ctx_dim = d_root * 2 + 4 + 6
        self.slot_to_step = nn.Sequential(
            nn.Linear(slot_ctx_dim, d_step),
            nn.LayerNorm(d_step),
            nn.GELU(),
        )
        if self.use_slot_attn:
            # Global 8-bar slot-level rhythm Transformer (captures 2-bar / 4-bar groove repetition across the full window!)
            self.slot_rhythm_in = nn.Linear(slot_ctx_dim + 8, d_step)
            self.slot_pos_emb = nn.Parameter(torch.zeros(1, SLOTS, d_step))
            g_enc = nn.TransformerEncoderLayer(
                d_model=d_step, nhead=4, dim_feedforward=d_step * 3,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.slot_rhythm_attn = nn.TransformerEncoder(g_enc, num_layers=2, enable_nested_tensor=False)
            self.slot_rhythm_norm = nn.LayerNorm(d_step)
            self.slot_groove_head = nn.Linear(d_step, 5 * STEPS)
        # Step-level local melody onset features (onset, dist-to-prev/next via conv, beat phase)
        self.step_pos_emb = nn.Embedding(16, d_step)  # step inside 4/4 bar (0..15)
        self.bar_pos_emb = nn.Embedding(8, d_step)    # bar inside 8-bar window (0..7)
        self.style_emb = nn.Embedding(len(STYLES), d_step, padding_idx=0)
        self.mel_step_conv = nn.Sequential(
            nn.Conv1d(1, d_step // 2, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_step // 2, d_step, kernel_size=3, padding=1),
        )
        self.step_in_norm = nn.LayerNorm(d_step)

        # Multi-scale dilated temporal convs over 128 sixteenth-note steps (16th, 8th, quarter, half-bar!)
        self.g_conv1 = nn.Conv1d(d_step, d_step, kernel_size=3, padding=1, dilation=1)
        self.g_conv2 = nn.Conv1d(d_step, d_step, kernel_size=3, padding=2, dilation=2)
        self.g_conv4 = nn.Conv1d(d_step, d_step, kernel_size=3, padding=4, dilation=4)
        self.g_conv8 = nn.Conv1d(d_step, d_step, kernel_size=3, padding=8, dilation=8)
        self.g_cnorm = nn.LayerNorm(d_step)
        self.g_drop = nn.Dropout(dropout)

        self.g_gru = nn.GRU(
            d_step, d_step // 2, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.g_gnorm = nn.LayerNorm(d_step)

        # Stage 1 independent role logits [B, 128, 5]
        self.groove_head1 = nn.Linear(d_step, 5)

        # Stage 2 coupled cross-role refinement (lets kick/bass/guitar/snare/hi-hat lock across steps!)
        self.cross_role_proj = nn.Sequential(
            nn.Linear(d_step + 5, d_step),
            nn.LayerNorm(d_step),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cross_role_conv = nn.Conv1d(d_step, d_step, kernel_size=3, padding=1)
        self.cross_role_norm = nn.LayerNorm(d_step)
        self.groove_head2 = nn.Linear(d_step, 5)

        step_ids = torch.arange(SLOTS * STEPS)
        self.register_buffer("step_in_bar_ids", step_ids % 16)
        self.register_buffer("bar_in_win_ids", step_ids // 16)

    def _circ_mix(self, h: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        b, t, _, d = h.shape
        g = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * d)
        return norm(h + F.gelu(lin(g)))

    @staticmethod
    def _window_pool(pc: torch.Tensor, radius: int) -> torch.Tensor:
        # pc: [B, T, 12] -> normalized mean over [t-radius .. t+radius]
        x = pc.transpose(1, 2)  # [B, 12, T]
        k = 2 * radius + 1
        s = F.avg_pool1d(x, kernel_size=k, stride=1, padding=radius, count_include_pad=False).transpose(1, 2)
        denom = s.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.where(s.sum(dim=-1, keepdim=True) > 1e-6, s / denom, torch.zeros_like(s))

    def forward_with_groove_features(
        self, x: torch.Tensor, style: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass also returning step-level pitch-invariant groove representation `g_feat [B, 128, d_step+5]`."""
        b, t, _ = x.shape
        pc = x[..., :12]        # [B, 16, 12]
        onsets = x[..., 12:20]  # [B, 16, 8]

        # Multi-scale PC views (all C12-equivariant!)
        pc_1b = self._window_pool(pc, 1)
        pc_2b = self._window_pool(pc, 2)
        pc_sum = pc.sum(dim=1, keepdim=True)
        pc_glob = torch.where(
            pc_sum.sum(dim=-1, keepdim=True) > 1e-6,
            pc_sum / pc_sum.sum(dim=-1, keepdim=True).clamp_min(1e-6),
            torch.zeros_like(pc_sum),
        ).expand_as(pc)

        # Pitch-invariant rhythmic & spectral-change scalars [B, 16, 3]
        density = onsets.mean(dim=-1, keepdim=True)
        has_mel = (pc.sum(dim=-1, keepdim=True) > 1e-5).float()
        pc_prev = torch.cat([pc[:, :1, :], pc[:, :-1, :]], dim=1)
        pc_l1 = 0.5 * (pc - pc_prev).abs().sum(dim=-1, keepdim=True)
        metric = self.slot_metric[:t].unsqueeze(0).expand(b, t, -1)
        inv_scalars = torch.cat([onsets, density, has_mel, pc_l1, metric], dim=-1)  # [B, 16, 17]

        # Rotate all 4 PC views relative to each root r=0..11 -> [B, 16, 12, 65]
        rot_blocks = [blk[..., self.rel_idx] for blk in (pc, pc_1b, pc_2b, pc_glob)]
        non_pc = inv_scalars.unsqueeze(-2).expand(b, t, 12, inv_scalars.shape[-1])
        rel_in = torch.cat(rot_blocks + [non_pc], dim=-1)

        h = self.harm_in(rel_in)
        h = self._circ_mix(h, self.circ1, self.cnorm1)
        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_gru, _ = self.harm_gru(h_bt)
        h = self.hnorm_gru(h + h_gru.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h = self._circ_mix(h, self.circ2, self.cnorm2)
        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_att = self.harm_attn(h_bt)
        h = self.hnorm_attn(h + h_att.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h = self._circ_mix(h, self.circ3, self.cnorm3)
        h = self.harm_drop(h)

        chords = self.chord_out(h).flatten(-2)  # [B, 16, 36]

        # ---- Pitch-invariant harmonic summary for step-level groove decoder ----
        p_ch = F.softmax(chords.detach(), dim=-1)
        ent = -(p_ch * (p_ch.clamp_min(1e-7).log())).sum(dim=-1, keepdim=True) / math.log(36.0)
        p_prev = torch.cat([p_ch[:, :1, :], p_ch[:, :-1, :]], dim=1)
        p_chg = (1.0 - (p_ch * p_prev).sum(dim=-1, keepdim=True)).clamp(0.0, 1.0)
        slot_ctx = torch.cat([
            h.mean(dim=2),
            h.max(dim=2).values,
            ent,
            p_chg,
            density,
            has_mel,
            metric,
        ], dim=-1)
        if style is None:
            style = torch.zeros(b, dtype=torch.long, device=x.device)
        if self.use_slot_attn:
            sr = self.slot_rhythm_in(torch.cat([slot_ctx, onsets], dim=-1)) + self.slot_pos_emb[:, :t] + self.style_emb(style)[:, None, :]
            sr = self.slot_rhythm_norm(self.slot_rhythm_attn(sr))
            slot_groove_prior = self.slot_groove_head(sr).unflatten(-1, (5, STEPS))  # [B, 16, 5, 8]
            step_ctx = (self.slot_to_step(slot_ctx) + sr).repeat_interleave(STEPS, dim=1)
        else:
            slot_groove_prior = None
            step_ctx = self.slot_to_step(slot_ctx).repeat_interleave(STEPS, dim=1)

        n_steps = t * STEPS
        mel_seq = onsets.reshape(b, 1, n_steps)
        mel_emb = self.mel_step_conv(mel_seq).transpose(1, 2)

        pos_emb = (
            self.step_pos_emb(self.step_in_bar_ids[:n_steps])[None, :, :]
            + self.bar_pos_emb(self.bar_in_win_ids[:n_steps])[None, :, :]
            + self.style_emb(style)[:, None, :]
        )
        g = self.step_in_norm(step_ctx + mel_emb + pos_emb)

        gt = g.transpose(1, 2)
        gc = (
            F.gelu(self.g_conv1(gt))
            + F.gelu(self.g_conv2(gt))
            + F.gelu(self.g_conv4(gt))
            + F.gelu(self.g_conv8(gt))
        ) * 0.25
        g = self.g_cnorm(g + self.g_drop(gc.transpose(1, 2)))
        g_gru, _ = self.g_gru(g)
        g = self.g_gnorm(g + self.g_drop(g_gru))

        logits1 = self.groove_head1(g)  # [B, 128, 5]
        cr = self.cross_role_proj(torch.cat([g, torch.sigmoid(logits1)], dim=-1))
        cr = self.cross_role_norm(cr + F.gelu(self.cross_role_conv(cr.transpose(1, 2)).transpose(1, 2)))
        logits2 = logits1 + self.groove_head2(cr)  # [B, 128, 5]

        groove = logits2.reshape(b, t, STEPS, 5).permute(0, 1, 3, 2).contiguous()
        if slot_groove_prior is not None:
            groove = groove + slot_groove_prior
        # Pitch-invariant step-level groove representation [B, 128, d_step + 5]
        groove_step = groove.permute(0, 1, 3, 2).reshape(b, n_steps, 5)
        g_feat = torch.cat([cr, groove_step], dim=-1)
        return chords, groove, g_feat

    def forward(self, x: torch.Tensor, style: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        chords, groove, _ = self.forward_with_groove_features(x, style)
        return chords, groove
