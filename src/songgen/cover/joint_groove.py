"""Joint 8-class Bass–Guitar–Kick (BGK) groove predictor built on frozen BandPlannerV2b.

Canonical bit ordering (EXPLICIT & IMMUTABLE):
  bit2 = bass   (role index 0)
  bit1 = guitar (role index 1)
  bit0 = kick   (role index 2)
  state = 4 * bass + 2 * guitar + 1 * kick  in {0..7}:
    0 = "000" (all 3 observed & silent)
    1 = "001" (kick only)
    2 = "010" (guitar only)
    3 = "011" (guitar + kick)
    4 = "100" (bass only)
    5 = "101" (bass + kick)
    6 = "110" (bass + guitar)
    7 = "111" (bass + guitar + kick)

Snare (role index 3) and hi_hat (role index 4) retain BandPlannerV2b's existing outputs.
Harmony branch and chord outputs are strictly frozen (`harmony_max_logit_shift == 0.0`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import SLOTS, STEPS
from .band_planner_v2 import BandPlannerV2

BGK_BIT_ORDER = "bit2=bass(0), bit1=guitar(1), bit0=kick(2) -> state = 4*bass + 2*guitar + 1*kick"
BGK_STATE_LABELS = ("000", "001", "010", "011", "100", "101", "110", "111")
# Shape [8, 3]: columns = (bass, guitar, kick)
BGK_STATE_BITS = (
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (0, 1, 1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, 0),
    (1, 1, 1),
)

HARMONY_PREFIXES = (
    "harm_in", "circ1", "cnorm1", "harm_gru", "hnorm_gru",
    "circ2", "cnorm2", "harm_attn", "hnorm_attn", "circ3", "cnorm3",
    "harm_drop", "chord_out",
)
LAST_GROOVE_BLOCK_PREFIXES = (
    "cross_role_proj", "cross_role_conv", "cross_role_norm", "groove_head2",
)


def freeze_v2b_harmony(base: BandPlannerV2) -> None:
    """Strictly freeze harmony backbone & chord output head (zero gradient, eval mode for dropout)."""
    for name, p in base.named_parameters():
        if name.startswith(HARMONY_PREFIXES):
            p.requires_grad_(False)


def configure_v2b_trainability(base: BandPlannerV2, *, unfreeze_last_groove_block: bool = False) -> None:
    """Freeze all of base V2b, optionally unfreezing ONLY the last groove block (never harmony!)."""
    for p in base.parameters():
        p.requires_grad_(False)
    if unfreeze_last_groove_block:
        for name, p in base.named_parameters():
            if name.startswith(LAST_GROOVE_BLOCK_PREFIXES):
                p.requires_grad_(True)
            assert not (p.requires_grad and name.startswith(HARMONY_PREFIXES))


def joint_bgk_loss(
    logits8: torch.Tensor,
    targets_bgk: torch.Tensor,
    *,
    use_partial: bool = True,
    class_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Exact 8-class joint cross-entropy with optional exact marginalization over partial observations.

    Args:
      logits8: [B, T, 8] (or [B, 16, 8_states, 8_steps] -> auto-normalized to [B, 128, 8])
      targets_bgk: [B, T, 3] (or [B, 16, 3, 8]) with values in {-1.0 (unobserved), 0.0 (silent), 1.0 (hit)}
      use_partial: if False, train ONLY on fully-observed rows (n_obs == 3).
                   if True, also marginalize over compatible states when n_obs in {1, 2}.
                   Rows with n_obs == 0 NEVER contribute loss or gradient!
      class_weights: optional [8] tensor of train-only class weights (applied to fully-observed rows).
      sample_weights: optional [B] style weights.
    """
    if logits8.ndim == 4:
        # [B, 16, 8_states, 8_steps] -> [B, 128, 8_states]
        B = logits8.shape[0]
        logits8 = logits8.permute(0, 1, 3, 2).reshape(B, -1, 8)
    if targets_bgk.ndim == 4:
        # [B, 16, 3, 8] -> [B, 128, 3]
        B = targets_bgk.shape[0]
        targets_bgk = targets_bgk.permute(0, 1, 3, 2).reshape(B, -1, 3)

    B, T, _ = logits8.shape
    obs = targets_bgk >= 0.0  # [B, T, 3]
    n_obs = obs.sum(dim=-1)   # [B, T] in {0, 1, 2, 3}
    y_bin = (targets_bgk > 0.0).long()  # [B, T, 3] (ignored where ~obs)

    full_mask = n_obs == 3
    partial_mask = (n_obs == 1) | (n_obs == 2)
    active_mask = (full_mask | partial_mask) if use_partial else full_mask

    counts = {
        "full_steps": int(full_mask.sum().item()),
        "partial_steps": int(partial_mask.sum().item()),
        "unobserved_steps": int((n_obs == 0).sum().item()),
        "active_steps": int(active_mask.sum().item()),
    }
    if not active_mask.any():
        # Return zero connected to graph so backward() is safe with zero gradient
        return (logits8 * 0.0).sum(), counts

    # Compatibility table: bits [8, 3]
    bits = torch.tensor(BGK_STATE_BITS, dtype=torch.long, device=logits8.device)  # [8, 3]
    # compat[b, t, c] = True iff state c agrees with EVERY observed role at (b, t)
    # (~obs) | (bits == y_bin) across role dim 3 -> all(dim=-1) -> [B, T, 8]
    match = (~obs.unsqueeze(-2)) | (bits.view(1, 1, 8, 3) == y_bin.unsqueeze(-2))
    compat = match.all(dim=-1)  # [B, T, 8]

    log_probs = F.log_softmax(logits8.float(), dim=-1)  # [B, T, 8]
    # Exact marginal log-probability over compatible states: log(sum_{c in compat} exp(log_probs[c]))
    masked_lp = torch.where(compat, log_probs, torch.full_like(log_probs, -1e9))
    marg_nll = -torch.logsumexp(masked_lp, dim=-1)  # [B, T], >= 0

    step_w = active_mask.float()
    if class_weights is not None:
        # Apply train-only class weights cleanly on fully-observed rows (exact target state c*)
        full_state = (4 * y_bin[..., 0] + 2 * y_bin[..., 1] + y_bin[..., 2]).clamp(0, 7)
        cw_full = class_weights.to(logits8.device, dtype=torch.float32)[full_state]
        step_w = torch.where(full_mask, cw_full, step_w)
    if sample_weights is not None:
        step_w = step_w * sample_weights.to(logits8.device, dtype=torch.float32).view(B, 1)

    loss = (marg_nll * step_w).sum() / step_w.sum().clamp_min(1.0)
    return loss, counts


def independent_bgk_bce_loss(
    logits3: torch.Tensor,
    targets_bgk: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Matched-budget independent role BCE loss over (bass, guitar, kick) with exact unobserved masking."""
    if logits3.ndim == 4:
        B = logits3.shape[0]
        logits3 = logits3.permute(0, 1, 3, 2).reshape(B, -1, 3)
    if targets_bgk.ndim == 4:
        B = targets_bgk.shape[0]
        targets_bgk = targets_bgk.permute(0, 1, 3, 2).reshape(B, -1, 3)

    B = logits3.shape[0]
    obs = targets_bgk >= 0.0  # [B, T, 3]
    n_obs = obs.sum(dim=-1)
    counts = {
        "full_steps": int((n_obs == 3).sum().item()),
        "partial_steps": int(((n_obs == 1) | (n_obs == 2)).sum().item()),
        "unobserved_steps": int((n_obs == 0).sum().item()),
        "active_steps": int((n_obs > 0).sum().item()),
    }
    if not obs.any():
        return (logits3 * 0.0).sum(), counts
    bce = F.binary_cross_entropy_with_logits(logits3.float(), targets_bgk.clamp_min(0.0).float(), reduction="none")
    w = obs.float()
    if sample_weights is not None:
        w = w * sample_weights.to(logits3.device, dtype=torch.float32).view(B, 1, 1)
    loss = (bce * w).sum() / w.sum().clamp_min(1.0)
    return loss, counts


def marginalize_joint_probs8(probs8: torch.Tensor) -> torch.Tensor:
    """Convert 8-class joint probabilities `[..., 8]` -> 3 role marginal probabilities `[..., 3]` (bass, guitar, kick)."""
    # bit2=bass: states 4,5,6,7 | bit1=guitar: states 2,3,6,7 | bit0=kick: states 1,3,5,7
    p_bass = probs8[..., 4] + probs8[..., 5] + probs8[..., 6] + probs8[..., 7]
    p_guitar = probs8[..., 2] + probs8[..., 3] + probs8[..., 6] + probs8[..., 7]
    p_kick = probs8[..., 1] + probs8[..., 3] + probs8[..., 5] + probs8[..., 7]
    return torch.stack([p_bass, p_guitar, p_kick], dim=-1).clamp(1e-6, 1.0 - 1e-6)


def decode_joint_bgk_argmax(probs8: torch.Tensor) -> torch.Tensor:
    """Select the single most probable joint state `argmax_c P(c|x)` -> binary `[..., 3]` (bass, guitar, kick)."""
    bits = torch.tensor(BGK_STATE_BITS, dtype=probs8.dtype, device=probs8.device)  # [8, 3]
    best = probs8.argmax(dim=-1)  # [...]
    return bits[best]


class GrooveBGKHead(nn.Module):
    """Lightweight step-level residual head operating strictly on V2b's pitch-invariant groove representation."""

    def __init__(self, in_dim: int, hidden: int = 96, out_dim: int = 8, dropout: float = 0.20):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, g_feat: torch.Tensor) -> torch.Tensor:
        # g_feat: [B, 128, in_dim] -> [B, 128, out_dim]
        h = self.proj(g_feat)
        hc = F.gelu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        h = self.norm(h + self.drop(hc))
        return self.out(h)


class BandPlannerV2Joint(nn.Module):
    """Opt-in wrapper around BandPlannerV2 adding either:
      - `head_type="joint8"`: 8-class joint (bass, guitar, kick) head + frozen V2b snare/hi_hat/harmony
      - `head_type="indep3"`: matched-budget 3-role independent (bass, guitar, kick) head + frozen V2b snare/hi_hat/harmony

    Exposes BOTH:
      - `forward_all(x, style)` -> `(chords, base_groove5, head_logits)`
      - `forward(x, style)` -> `(chords, groove5_logits)` drop-in compatible with `band_cover.plan()`!
        (snare=3, hi_hat=4 come directly from V2b; bass/guitar/kick=0..2 come from the new head
        according to `self.decode_mode` in `{"marginal", "joint_argmax"}`).
    """

    def __init__(
        self,
        base: BandPlannerV2,
        *,
        head_type: Literal["joint8", "indep3"] = "joint8",
        head_hidden: int = 96,
        head_dropout: float = 0.20,
        decode_mode: Literal["marginal", "joint_argmax"] = "marginal",
    ):
        super().__init__()
        self.base = base
        self.head_type = head_type
        self.head_hidden = int(head_hidden)
        self.decode_mode = decode_mode
        self.conditioned = base.conditioned
        in_dim = base.d_step + 5
        out_dim = 8 if head_type == "joint8" else 3
        self.bgk_head = GrooveBGKHead(in_dim=in_dim, hidden=head_hidden, out_dim=out_dim, dropout=head_dropout)
        # Initialize output bias cleanly near base V2b logits so training starts smoothly
        self.base_thresholds: list[float] | None = None

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen harmony modules permanently in eval() so dropout NEVER perturbs chord logits!
        for name, mod in self.base.named_children():
            if name in HARMONY_PREFIXES:
                mod.eval()
        # Also if base groove blocks are frozen, keep them in eval() for deterministic representation!
        for name, mod in self.base.named_children():
            if not any(p.requires_grad for p in mod.parameters()):
                mod.eval()
        return self

    def forward_all(
        self, x: torch.Tensor, style: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (chords [B,16,36], base_groove5 [B,16,5,8], head_logits [B,16,out_dim,8])."""
        b, t, _ = x.shape
        chords, base_groove, g_feat = self.base.forward_with_groove_features(x, style)
        head_step = self.bgk_head(g_feat)  # [B, 128, 8 or 3]
        if self.head_type == "indep3":
            # Residual over base V2b BGK logits (fair matched-budget residual architecture!)
            base_bgk_step = base_groove[:, :, :3, :].permute(0, 1, 3, 2).reshape(b, t * STEPS, 3)
            head_step = head_step + base_bgk_step
        head_logits = head_step.reshape(b, t, STEPS, -1).permute(0, 1, 3, 2).contiguous()  # [B, 16, out_dim, 8]
        return chords, base_groove, head_logits

    def forward(self, x: torch.Tensor, style: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop-in BandPlanner API returning (chords [B,16,36], groove5_logits [B,16,5,8])."""
        chords, base_groove, head_logits = self.forward_all(x, style)
        out_groove = base_groove.clone()
        if self.head_type == "indep3":
            out_groove[:, :, :3, :] = head_logits
        else:
            # head_logits: [B, 16, 8_states, 8_steps]
            probs8 = F.softmax(head_logits, dim=2)  # over 8 states
            probs8_t = probs8.permute(0, 1, 3, 2)   # [B, 16, 8_steps, 8_states]
            if self.decode_mode == "joint_argmax":
                # Hard joint MAP bits mapped to strong logits (+/- 6.0) so threshold in (0.1..0.9) preserves exact MAP!
                bits = decode_joint_bgk_argmax(probs8_t)  # [B, 16, 8_steps, 3] in {0, 1}
                bgk_logits = (bits * 2.0 - 1.0) * 6.0
                out_groove[:, :, :3, :] = bgk_logits.permute(0, 1, 3, 2)
            else:
                # Exact marginal probabilities -> exact logit(p) so sigmoid(logit(p)) == p in band_cover.plan()!
                marg = marginalize_joint_probs8(probs8_t)  # [B, 16, 8_steps, 3]
                bgk_logits = torch.logit(marg.clamp(1e-5, 1.0 - 1e-5))
                out_groove[:, :, :3, :] = bgk_logits.permute(0, 1, 3, 2)
        return chords, out_groove


def save_joint_groove_checkpoint(
    path: Path,
    model: BandPlannerV2Joint,
    *,
    groove_thresholds: list[float],
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "arch": "band_planner_v2_joint",
        "head_type": model.head_type,
        "head_hidden": model.head_hidden,
        "decode_mode": model.decode_mode,
        "bit_order": BGK_BIT_ORDER,
        "d_root": model.base.d_root,
        "d_step": model.base.d_step,
        "use_slot_attn": model.base.use_slot_attn,
        "width": model.base.d_step,
        "conditioned": model.base.conditioned,
        "groove_thresholds": [float(v) for v in groove_thresholds],
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_joint_groove_checkpoint(
    path: Path,
    *,
    decode_mode_override: str | None = None,
) -> tuple[BandPlannerV2Joint, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    base = BandPlannerV2(
        d_root=int(blob.get("d_root", 48)),
        d_step=int(blob.get("d_step", 96)),
        dropout=0.0,
        conditioned=bool(blob.get("conditioned", True)),
        use_slot_attn=bool(blob.get("use_slot_attn", True)),
    )
    dmode = decode_mode_override or blob.get("decode_mode", "marginal")
    model = BandPlannerV2Joint(
        base,
        head_type=blob.get("head_type", "joint8"),
        head_hidden=int(blob.get("head_hidden", 96)),
        head_dropout=0.0,
        decode_mode=dmode,
    )
    model.load_state_dict(blob["state_dict"])
    model.groove_thresholds = blob.get("groove_thresholds", [0.41, 0.31, 0.45, 0.26, 0.27])
    return model.eval(), blob
