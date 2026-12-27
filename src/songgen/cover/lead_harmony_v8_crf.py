"""LeadHarmonyV8CRF: C12-Equivariant Melodic Self-Similarity Attention + Dynamic Boundary-Gated C12-Tied Linear-Chain CRF.

Strictly melody-only: uses ONLY v5_full (260-dim) melody-only features — NEVER bass, backing tracks,
chord markers, reference key, or future labels.
Guaranteed 100% exact C12 transposition equivariance across emissions, forward-backward marginals,
and Viterbi decoded sequences!

Key innovations over V4 / V5B / V6:
1. Transposition-invariant melodic self-similarity attention bias (`S_sim [B, H, T, T]`):
   Explicitly connects repeating verse/chorus phrases 16/32/48 bars apart via ±1-bar pitch-class
   cosine similarity and 4-bar metric phase alignment.
2. End-to-end Dynamic Boundary-Gated C12-Tied Linear-Chain CRF (`C12DynamicCRF`):
   - Only 48 static transition parameters `T_rel[Δroot, q_prev, q_curr]` (100% C12-equivariant, zero overfit).
   - Dynamic per-slot stay/change gates from the transposition-invariant boundary representation.
   - Exact partial-label Forward-Backward marginal log-likelihood (properly marginalizing over unlabeled
     `-100` slots without corrupting sequence gradients).
   - Exact Viterbi decoding + exact Forward-Backward marginal posteriors `log P(y_t | x)` for top-k,
     calibration (NLL/ECE), and seamless integration with `LongGapPhraseBridgeNet`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .lead_harmony import chord24_to_36
from .lead_harmony_v5 import extract_lead_v5_full_features, slice_v5_feature_mode


@torch.jit.script
def _crf_forward_jit(
    em: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    t_static: torch.Tensor,
    s0: torch.Tensor,
    eye24: torch.Tensor,
) -> torch.Tensor:
    T = em.shape[1]
    not_eye = 1.0 - eye24
    alpha = em[:, 0] + s0.unsqueeze(0)
    for t in range(1, T):
        g_t = gt[:, t]
        t_mat = (
            t_static.unsqueeze(0)
            + g_t[:, 0].view(-1, 1, 1) * eye24.unsqueeze(0)
            + g_t[:, 1].view(-1, 1, 1) * not_eye.unsqueeze(0)
        )
        scores = alpha.unsqueeze(2) + t_mat + em[:, t].unsqueeze(1)
        nxt = torch.logsumexp(scores, dim=1)
        alpha = torch.where(mask[:, t : t + 1], nxt, alpha)
    return torch.logsumexp(alpha, dim=-1)


@torch.jit.script
def _crf_viterbi_jit(
    em: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    t_static: torch.Tensor,
    s0: torch.Tensor,
    eye24: torch.Tensor,
) -> torch.Tensor:
    B = em.shape[0]
    T = em.shape[1]
    not_eye = 1.0 - eye24
    score = em[:, 0] + s0.unsqueeze(0)
    bp = torch.zeros((B, T, 24), dtype=torch.long, device=em.device)
    for t in range(1, T):
        g_t = gt[:, t]
        t_mat = (
            t_static.unsqueeze(0)
            + g_t[:, 0].view(-1, 1, 1) * eye24.unsqueeze(0)
            + g_t[:, 1].view(-1, 1, 1) * not_eye.unsqueeze(0)
        )
        cand = score.unsqueeze(2) + t_mat
        best_prev_score, best_prev_idx = cand.max(dim=1)
        nxt = best_prev_score + em[:, t]
        score = torch.where(mask[:, t : t + 1], nxt, score)
        bp[:, t] = best_prev_idx

    lengths = mask.long().sum(dim=1)
    paths = torch.zeros((B, T), dtype=torch.long, device=em.device)
    for b in range(B):
        L = int(lengths[b].item())
        if L <= 0:
            continue
        cur = int(score[b].argmax().item())
        paths[b, L - 1] = cur
        for t in range(L - 2, -1, -1):
            cur = int(bp[b, t + 1, cur].item())
            paths[b, t] = cur
    return paths


class C12DynamicCRF(nn.Module):
    """C12 pitch-equivariant dynamic boundary-gated linear-chain CRF over 24 maj/min chord states."""

    def __init__(self, n_states: int = 24):
        super().__init__()
        assert n_states == 24
        self.n_states = n_states
        # 12 relative root intervals x 2 prev qualities x 2 curr qualities = 48 static params!
        trans_init = torch.zeros(12, 2, 2)
        trans_init[0, 0, 0] = 0.80  # gentle stay prior
        trans_init[0, 1, 1] = 0.80
        self.trans_rel = nn.Parameter(trans_init)
        # C12-invariant initial quality prior (2 params repeated across 12 roots)
        self.start_qual = nn.Parameter(torch.zeros(2))

        idx = torch.arange(24)
        r = idx // 2
        q = idx % 2
        self.register_buffer("delta_r", (r[None, :] - r[:, None]) % 12)  # [24, 24]
        self.register_buffer("q_i", q[:, None].expand(24, 24).clone())
        self.register_buffer("q_j", q[None, :].expand(24, 24).clone())
        self.register_buffer("eye24", torch.eye(24))

    def static_transitions(self) -> torch.Tensor:
        """Expand 48 relative params -> [24, 24] C12-equivariant transition matrix."""
        return self.trans_rel[self.delta_r, self.q_i, self.q_j]

    def start_scores(self) -> torch.Tensor:
        return self.start_qual.repeat(12)  # [24]

    def _step_trans(self, t_static: torch.Tensor, gate_t: torch.Tensor) -> torch.Tensor:
        stay = gate_t[:, 0].view(-1, 1, 1) * self.eye24.unsqueeze(0)
        chg = gate_t[:, 1].view(-1, 1, 1) * (1.0 - self.eye24).unsqueeze(0)
        return t_static.unsqueeze(0) + stay + chg  # [B, 24, 24]

    def nll_loss(
        self,
        emissions: torch.Tensor,
        targets: torch.Tensor,
        gates: torch.Tensor,
        mask: torch.Tensor,
        slot_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact partial-label marginal CRF negative log-likelihood (batched [2*B] TorchScript forward)."""
        em = emissions.float()
        gt = gates.float()
        obs_mask = (targets >= 0) & mask
        safe_tgt = targets.clamp_min(0)
        one_hot = F.one_hot(safe_tgt, num_classes=self.n_states).bool()
        clamped_em = torch.where(
            obs_mask.unsqueeze(-1) & (~one_hot),
            torch.full_like(em, -1e4),
            em,
        )
        B = em.shape[0]
        both_em = torch.cat([em, clamped_em], dim=0)
        both_gt = torch.cat([gt, gt], dim=0)
        both_mask = torch.cat([mask, mask], dim=0)
        both_z = _crf_forward_jit(
            both_em, both_gt, both_mask,
            self.static_transitions().float(), self.start_scores().float(), self.eye24.float(),
        )
        log_z, log_z_obs = both_z[:B], both_z[B:]
        seq_nll = (log_z - log_z_obs).clamp_min(0.0)
        if slot_weights is not None:
            sw = (slot_weights.float() * obs_mask.float()).sum(dim=-1) / obs_mask.float().sum(dim=-1).clamp_min(1.0)
            return (seq_nll * sw).sum() / obs_mask.float().sum().clamp_min(1.0)
        return seq_nll.sum() / obs_mask.float().sum().clamp_min(1.0)

    @torch.inference_mode()
    def forward_backward_marginals(
        self,
        emissions: torch.Tensor,
        gates: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact log P(y_t = c | x) [B, T, 24] via Forward-Backward algorithm."""
        em = emissions.float()
        gt = gates.float()
        B, T, C = em.shape
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=em.device)
        t_static = self.static_transitions().float()
        s0 = self.start_scores().float()

        alphas = [em[:, 0] + s0.unsqueeze(0)]
        for t in range(1, T):
            t_mat = self._step_trans(t_static, gt[:, t])
            scores = alphas[-1].unsqueeze(2) + t_mat + em[:, t].unsqueeze(1)
            nxt = torch.logsumexp(scores, dim=1)
            m = mask[:, t : t + 1]
            alphas.append(torch.where(m, nxt, alphas[-1]))
        alpha_all = torch.stack(alphas, dim=1)
        log_z = torch.logsumexp(alpha_all[:, -1], dim=-1)

        betas = [torch.zeros((B, C), dtype=torch.float32, device=em.device)]
        for t in range(T - 2, -1, -1):
            t_mat = self._step_trans(t_static, gt[:, t + 1])
            scores = t_mat + em[:, t + 1].unsqueeze(1) + betas[-1].unsqueeze(1)
            nxt = torch.logsumexp(scores, dim=2)
            m = mask[:, t + 1 : t + 2]
            betas.append(torch.where(m, nxt, betas[-1]))
        beta_all = torch.stack(betas[::-1], dim=1)

        log_marg = alpha_all + beta_all - log_z.view(B, 1, 1)
        return F.log_softmax(log_marg, dim=-1)

    @torch.inference_mode()
    def viterbi_decode(
        self,
        emissions: torch.Tensor,
        gates: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact globally optimal Viterbi chord sequence [B, T] (int64, TorchScript accelerated)."""
        em = emissions.float()
        gt = gates.float()
        B, T, _ = em.shape
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=em.device)
        return _crf_viterbi_jit(
            em, gt, mask,
            self.static_transitions().float(), self.start_scores().float(), self.eye24.float(),
        )


class SelfSimTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer with additive transposition-invariant melodic self-similarity bias."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.28):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )
        # Per-head learnable weights for [1bar_melody_sim, 4bar_phase_melody_sim]
        self.sim_head_w = nn.Parameter(torch.full((n_heads, 2), 0.4))

    def forward(
        self,
        h: torch.Tensor,
        sim_feats: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # h: [N, T, D], sim_feats: [N, T, T, 2]
        N, T, _ = h.shape
        # Compute additive attention bias [N * n_heads, T, T]
        bias = torch.einsum("nijk,hk->nhij", sim_feats, self.sim_head_w).reshape(N * self.n_heads, T, T)
        if key_padding_mask is not None:
            # Mask out padded keys cleanly
            kpm_exp = key_padding_mask.unsqueeze(1).expand(N, self.n_heads, T).reshape(N * self.n_heads, 1, T)
            bias = bias.masked_fill(kpm_exp, -1e4)
        q = self.norm1(h)
        out, _ = self.attn(q, q, q, attn_mask=bias, need_weights=False)
        h = h + self.drop1(out)
        h = h + self.ff(self.norm2(h))
        return h


class LeadHarmonyV8CRFNet(nn.Module):
    """C12-Equivariant Melodic Self-Similarity + Dynamic Boundary-Gated C12-Tied Linear-Chain CRF."""

    def __init__(
        self,
        n_pc_blocks: int = 19,
        n_scalars: int = 32,
        *,
        d_root: int = 64,
        num_gru_layers: int = 2,
        num_attn_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.n_pc_blocks = n_pc_blocks
        self.n_scalars = n_scalars
        self.in_dim = 12 * n_pc_blocks + n_scalars
        self.d_root = d_root
        self.num_gru_layers = num_gru_layers
        self.num_attn_layers = num_attn_layers
        self.n_heads = n_heads
        self.dropout = dropout

        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)

        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Density-aware gate for sparse/silent slots
        self.sparse_gate = nn.Sequential(
            nn.Linear(n_scalars, d_root),
            nn.GELU(),
            nn.Linear(d_root, d_root),
            nn.Sigmoid(),
        )
        self.circ1 = nn.Linear(d_root * 12, d_root)
        self.cnorm1 = nn.LayerNorm(d_root)

        self.gru = nn.GRU(
            d_root, d_root // 2, num_layers=num_gru_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_gru_layers > 1 else 0.0,
        )
        self.gnorm = nn.LayerNorm(d_root)
        self.circ2 = nn.Linear(d_root * 12, d_root)
        self.cnorm2 = nn.LayerNorm(d_root)

        self.sim_attn_layers = nn.ModuleList([
            SelfSimTransformerLayer(d_root, n_heads=n_heads, dropout=dropout)
            for _ in range(num_attn_layers)
        ])
        self.anorm = nn.LayerNorm(d_root)
        self.circ3 = nn.Linear(d_root * 12, d_root)
        self.cnorm3 = nn.LayerNorm(d_root)
        self.drop = nn.Dropout(dropout)

        self.root_out = nn.Linear(d_root, 1)
        self.qual_out = nn.Linear(d_root, 2)

        # Shared transposition-invariant boundary representation -> both boundary BCE & CRF stay/change gates!
        self.boundary_mlp = nn.Sequential(
            nn.Linear(d_root * 4 + n_scalars, d_root),
            nn.LayerNorm(d_root),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.boundary_head = nn.Linear(d_root, 1)
        self.crf_gate_head = nn.Linear(d_root, 2)  # [delta_stay, delta_chg]
        nn.init.zeros_(self.crf_gate_head.weight)
        nn.init.zeros_(self.crf_gate_head.bias)

        self.crf = C12DynamicCRF(24)

    def _circ_mix(self, h: torch.Tensor, lin: nn.Linear, norm: nn.LayerNorm) -> torch.Tensor:
        b, t, _, d = h.shape
        g = h[:, :, self.rel_idx, :].reshape(b, t, 12, 12 * d)
        return norm(h + F.gelu(lin(g)))

    @staticmethod
    def _build_melodic_self_sim(x: torch.Tensor) -> torch.Tensor:
        """Build [B, T, T, 2] strictly transposition-invariant melodic self-similarity matrix."""
        B, T, _ = x.shape
        # Use ±1-bar (cols 60:72) + current-slot (cols 0:12) pitch-class histograms
        pc = x[..., 60:72] + 0.5 * x[..., 0:12]  # [B, T, 12]
        nrm = pc.norm(dim=-1, keepdim=True)
        u = torch.where(nrm > 1e-6, pc / nrm.clamp_min(1e-6), torch.zeros_like(pc))
        sim = torch.bmm(u, u.transpose(1, 2)).clamp(0.0, 1.0)  # [B, T, T] — invariant under ANY cyclic shift!
        t_idx = torch.arange(T, device=x.device)
        not_self = (t_idx[:, None] != t_idx[None, :]).float().unsqueeze(0)
        phase4 = (((t_idx[:, None] - t_idx[None, :]) % 8) == 0).float().unsqueeze(0)
        s1 = sim * not_self
        s2 = sim * phase4 * not_self
        return torch.stack([s1, s2], dim=-1)  # [B, T, T, 2]

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, _ = x.shape
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(self.n_pc_blocks)]
        sc = x[..., 12 * self.n_pc_blocks :]
        non_pc = sc.unsqueeze(-2).expand(b, t, 12, self.n_scalars)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)

        h = self.in_proj(rel_in)
        g_sp = self.sparse_gate(sc).unsqueeze(2)  # [B, T, 1, D]
        h = h * (0.5 + g_sp)
        h = self._circ_mix(h, self.circ1, self.cnorm1)

        h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
        h_gru, _ = self.gru(h_bt)
        h = self.gnorm(h + h_gru.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
        h = self._circ_mix(h, self.circ2, self.cnorm2)

        if self.num_attn_layers > 0:
            sim_feats = self._build_melodic_self_sim(x)  # [B, T, T, 2]
            sim_exp = sim_feats.unsqueeze(1).expand(b, 12, t, t, 2).reshape(b * 12, t, t, 2)
            kpm = (
                key_padding_mask.unsqueeze(1).expand(b, 12, t).reshape(b * 12, t)
                if key_padding_mask is not None
                else None
            )
            h_bt = h.permute(0, 2, 1, 3).reshape(b * 12, t, self.d_root)
            for layer in self.sim_attn_layers:
                h_bt = layer(h_bt, sim_exp, key_padding_mask=kpm)
            h = self.anorm(h + h_bt.reshape(b, 12, t, self.d_root).permute(0, 2, 1, 3))
            h = self._circ_mix(h, self.circ3, self.cnorm3)

        h = self.drop(h)
        root_logits = self.root_out(h).squeeze(-1)  # [B, T, 12]
        qual_logits_2 = self.qual_out(h)            # [B, T, 12, 2]
        chord24_logits = (root_logits.unsqueeze(-1) + qual_logits_2).flatten(-2)  # [B, T, 24]

        h_prev = torch.cat([h[:, :1], h[:, :-1]], dim=1)
        dh = (h - h_prev).abs()
        b_in = torch.cat([
            h.mean(dim=2),
            h.max(dim=2).values,
            dh.mean(dim=2),
            dh.max(dim=2).values,
            sc,
        ], dim=-1)
        b_hid = self.boundary_mlp(b_in)
        change_logits = self.boundary_head(b_hid).squeeze(-1)  # [B, T]
        crf_gates = self.crf_gate_head(b_hid)                  # [B, T, 2]

        return {
            "root_logits": root_logits,
            "qual_logits": qual_logits_2,
            "chord24_logits": chord24_logits,
            "change_logits": change_logits,
            "crf_gates": crf_gates,
        }


def save_v8_crf_checkpoint(
    path: Path,
    model: LeadHarmonyV8CRFNet,
    *,
    feature_mode: str = "v5_full",
    arch_kwargs: dict,
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "format": "lead_harmony_v8_crf",
        "arch": "equivariant_crf_v8",
        "feature_mode": feature_mode,
        "arch_kwargs": arch_kwargs,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_v8_crf_checkpoint(path: Path) -> tuple[LeadHarmonyV8CRFNet, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    kw = {**blob["arch_kwargs"], "dropout": 0.0}
    model = LeadHarmonyV8CRFNet(**kw)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


@torch.inference_mode()
def predict_v8_crf_harmony_detailed(
    lead: list[tuple[int, int, int]],
    bars: int,
    model: LeadHarmonyV8CRFNet,
    blob: dict,
    *,
    device: torch.device | None = None,
) -> dict:
    """Predict Viterbi chord24/36 sequence + calibrated forward-backward marginal log-probs strictly from melody."""
    full_f = extract_lead_v5_full_features(lead, bars)
    feats = slice_v5_feature_mode(full_f, blob.get("feature_mode", "v5_full"))
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
    out = model(x)
    em = out["chord24_logits"]
    gt = out["crf_gates"]
    viterbi24 = model.crf.viterbi_decode(em, gt)[0].cpu().numpy()
    marg_logp24 = model.crf.forward_backward_marginals(em, gt)[0].cpu().numpy()
    p_chg = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
    return {
        "path24": viterbi24,
        "path36": chord24_to_36(viterbi24),
        "marginal_logp24": marg_logp24,
        "p_change": p_chg,
    }
