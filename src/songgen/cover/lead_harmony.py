"""Melody-only contextual harmony prediction and learned Viterbi sequence decoding.

Strictly melody-only: every feature, key estimate, and neural prediction is computed solely from
monophonic melody notes (pos, pitch, dur) and bar count — NEVER from bass, backing tracks,
chord markers, or reference key annotations.

Completely decoupled from BandPlanner.groove so existing groove logits remain 100% bit-for-bit
identical (max_abs_groove_logit_diff == 0.0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .band_plan import STEPS

LEAD_FEAT_DIM = 72
N_CHORDS_24 = 24  # 12 roots * {0: major, 1: minor}

# Krumhansl-Schmuckler tonal profiles (used strictly on melody pitch-class histograms)
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
MAJOR_SCALE = frozenset((0, 2, 4, 5, 7, 9, 11))
MINOR_SCALE = frozenset((0, 2, 3, 5, 7, 8, 10, 11))  # natural + harmonic leading tone


def chord24_to_36(idx24: int | np.ndarray) -> int | np.ndarray:
    """Map 24-class (root*2 + {0:maj,1:min}) to 36-class planner index (root*3 + {0:maj,1:min})."""
    if isinstance(idx24, np.ndarray):
        return (idx24 // 2) * 3 + (idx24 % 2)
    return (int(idx24) // 2) * 3 + (int(idx24) % 2)


def chord36_to_24(idx36: np.ndarray) -> np.ndarray:
    """Map 36-class logits/logprobs [..., 36] -> 24-class [..., 24] by dropping the power class."""
    r = idx36.reshape(*idx36.shape[:-1], 12, 3)
    return r[..., :2].reshape(*idx36.shape[:-1], 24)


def extract_lead_slot_features(lead: list[tuple[int, int, int]], bars: int) -> np.ndarray:
    """Extract [n_slots, 72] strictly melody-only features distinguishing strong/sustained vs passing notes.

    Feature layout:
      [0:12]  Strong-beat pitch-class weights (beats 1/3 weighted 2.0, beats 2/4 weighted 1.3)
      [12:24] Sustained/long-note pitch-class weights (note dur >= 4 sixteenths)
      [24:36] Short/passing offbeat pitch-class weights (dur <= 2 or non-beat onset)
      [36:48] Local ±4-bar (±8-slot) context pitch-class histogram (captures local key & modulation)
      [48:60] Global song melody pitch-class histogram (captures tonic center from melody alone)
      [60:72] Transposition-invariant metric/rhythmic/phrase cues (downbeat, 4-bar/8-bar position,
              coverage, strong onset, long note flag, onset density, prev/next rest boundaries)
    """
    n_slots = max(1, int(bars) * 2)
    strong_pc = np.zeros((n_slots, 12), dtype=np.float32)
    long_pc = np.zeros((n_slots, 12), dtype=np.float32)
    pass_pc = np.zeros((n_slots, 12), dtype=np.float32)
    raw_pc = np.zeros((n_slots, 12), dtype=np.float32)
    active_steps = np.zeros(n_slots, dtype=np.float32)
    onsets_per_slot = np.zeros(n_slots, dtype=np.float32)
    strong_onset = np.zeros(n_slots, dtype=np.float32)
    has_long = np.zeros(n_slots, dtype=np.float32)

    max_step = n_slots * STEPS
    for pos, pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0 = max(0, int(pos))
        p1 = min(max_step, int(pos + dur))
        pc = int(pitch) % 12
        is_long = dur >= 4
        is_short = dur <= 2
        onset_in_slot = pos % STEPS

        s0 = p0 // STEPS
        s1 = (p1 - 1) // STEPS
        if 0 <= pos < max_step:
            on_sl = pos // STEPS
            onsets_per_slot[on_sl] += 1.0
            if onset_in_slot == 0:
                strong_onset[on_sl] = 1.0

        for sl in range(s0, s1 + 1):
            sl_start = sl * STEPS
            sl_end = sl_start + STEPS
            a = max(p0, sl_start)
            b = min(p1, sl_end)
            ov = b - a
            if ov <= 0:
                continue
            raw_pc[sl, pc] += ov
            active_steps[sl] += ov
            # Check whether this note sounds on strong beat positions (0 or 4) of the half-bar
            w_strong = 0.0
            if a <= sl_start < b:
                w_strong += 2.0
            if a <= sl_start + 4 < b:
                w_strong += 1.3
            if w_strong > 0.0:
                strong_pc[sl, pc] += w_strong * (1.2 if is_long else 1.0)
            if is_long:
                long_pc[sl, pc] += ov
                has_long[sl] = 1.0
            if is_short or (a == pos and onset_in_slot not in (0, 4)):
                pass_pc[sl, pc] += ov

    feats = np.zeros((n_slots, LEAD_FEAT_DIM), dtype=np.float32)

    def _norm_rows(arr: np.ndarray) -> np.ndarray:
        s = arr.sum(axis=-1, keepdims=True)
        return np.where(s > 1e-6, arr / np.maximum(s, 1e-6), 0.0)

    feats[:, 0:12] = _norm_rows(strong_pc)
    feats[:, 12:24] = _norm_rows(long_pc)
    feats[:, 24:36] = _norm_rows(pass_pc)

    # Local ±8-slot (±4-bar) sliding context histogram (fast prefix sum!)
    csum = np.vstack([np.zeros((1, 12), dtype=np.float32), np.cumsum(raw_pc, axis=0)])
    idx = np.arange(n_slots)
    lo = np.maximum(0, idx - 8)
    hi = np.minimum(n_slots, idx + 9)
    local_pc = csum[hi] - csum[lo]
    feats[:, 36:48] = _norm_rows(local_pc)

    # Global song pitch-class histogram
    glob_raw = raw_pc.sum(axis=0, keepdims=True)
    glob_norm = _norm_rows(glob_raw)
    feats[:, 48:60] = np.repeat(glob_norm, n_slots, axis=0)

    # Metric, rhythmic, and phrase boundary features [60:72]
    bar_idx = idx // 2
    feats[:, 60] = (idx % 2 == 0).astype(np.float32)
    for k in range(4):
        feats[:, 61 + k] = ((bar_idx % 4) == k).astype(np.float32)
    feats[:, 65] = ((bar_idx % 8) >= 4).astype(np.float32)
    feats[:, 66] = np.clip(active_steps / float(STEPS), 0.0, 1.0)
    feats[:, 67] = strong_onset
    feats[:, 68] = has_long
    feats[:, 69] = np.clip(onsets_per_slot / 4.0, 0.0, 1.0)
    is_rest = active_steps <= 1e-6
    feats[1:, 70] = is_rest[:-1].astype(np.float32)
    feats[0, 70] = 1.0
    feats[:-1, 71] = is_rest[1:].astype(np.float32)
    feats[-1, 71] = 1.0
    return feats


def transpose_lead_features(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Exact pitch transposition of [..., 72] lead features by `shift` semitones."""
    if shift % 12 == 0:
        return x
    parts = [x[..., 12 * i : 12 * (i + 1)].roll(shift, dims=-1) for i in range(5)]
    parts.append(x[..., 60:])
    return torch.cat(parts, dim=-1)


_KS_PROFILES_24 = np.zeros((24, 12), dtype=np.float32)
for _t in range(12):
    for _m, _p in enumerate((KS_MAJOR, KS_MINOR)):
        _r = np.roll(_p, _t)
        _r = _r - _r.mean()
        _KS_PROFILES_24[2 * _t + _m] = _r / max(float(np.linalg.norm(_r)), 1e-8)


def estimate_melody_key_distribution(pc_hist: np.ndarray, temp: float = 0.18) -> np.ndarray:
    """Soft probability distribution over 24 keys (12 tonics * {maj, min}) strictly from melody histogram."""
    total = float(pc_hist.sum())
    if total <= 1e-6:
        return np.full(24, 1.0 / 24.0, dtype=np.float32)
    h = (pc_hist / total).astype(np.float32)
    hc = h - h.mean()
    norm = float(np.linalg.norm(hc))
    if norm <= 1e-8:
        return np.full(24, 1.0 / 24.0, dtype=np.float32)
    scores = (_KS_PROFILES_24 @ (hc / norm)).astype(np.float32)
    z = (scores - scores.max()) / max(temp, 1e-3)
    p = np.exp(z)
    return (p / p.sum()).astype(np.float32)


class ChordSequenceDecoder:
    """Candidate A: Learned transposition-invariant transition grammar + soft modulation-safe melody-key prior + Viterbi."""

    def __init__(
        self,
        log_trans_downbeat: np.ndarray,
        log_trans_midbar: np.ndarray,
        log_init: np.ndarray,
        rel_chord_given_key_logp: np.ndarray,
        *,
        trans_weight: float = 0.35,
        key_weight: float = 0.30,
        local_key_blend: float = 0.65,
    ):
        self.log_trans_downbeat = np.asarray(log_trans_downbeat, dtype=np.float32)  # [24, 24]
        self.log_trans_midbar = np.asarray(log_trans_midbar, dtype=np.float32)      # [24, 24]
        self.log_init = np.asarray(log_init, dtype=np.float32)                      # [24]
        self.rel_chord_given_key_logp = np.asarray(rel_chord_given_key_logp, dtype=np.float32)  # [2, 24]
        self.trans_weight = float(trans_weight)
        self.key_weight = float(key_weight)
        self.local_key_blend = float(local_key_blend)

    @classmethod
    def fit_from_train_songs(cls, train_songs: list[dict], *, alpha_trans: float = 1.0, alpha_key: float = 1.0) -> "ChordSequenceDecoder":
        """Learn transition matrices and key-relative chord priors strictly from training songs."""
        # Pool transposition-invariantly: count[(prev_q, delta_r, next_q)] for downbeat & midbar
        c_down = np.full((2, 12, 2), alpha_trans, dtype=np.float64)
        c_mid = np.full((2, 12, 2), alpha_trans, dtype=np.float64)
        init_q = np.full(2, 1.0, dtype=np.float64)
        # Key-relative chord counts: key_mode (0=maj, 1=min) -> rel_root (0..11), chord_q (0=maj, 1=min)
        c_key = np.full((2, 24), alpha_key, dtype=np.float64)

        for song in train_songs:
            mm = song["majmin"]
            n_slots = song["n_slots"]
            feats = extract_lead_slot_features(song["lead"], song["bars"])
            # Estimate song key strictly from melody (no gold key!)
            g_probs = estimate_melody_key_distribution(feats[0, 48:60])
            top_k = int(g_probs.argmax())
            k_tonic, k_mode = top_k // 2, top_k % 2

            for t in range(n_slots):
                if mm[t] < 0:
                    continue
                r_t, q_t = int(mm[t]) // 3, int(mm[t]) % 3
                if q_t not in (0, 1):
                    continue
                if t == 0:
                    init_q[q_t] += 1.0
                rel_r = (r_t - k_tonic) % 12
                c_key[k_mode, 2 * rel_r + q_t] += 1.0
                if t > 0 and mm[t - 1] >= 0:
                    r_p, q_p = int(mm[t - 1]) // 3, int(mm[t - 1]) % 3
                    if q_p in (0, 1):
                        dr = (r_t - r_p) % 12
                        if t % 2 == 0:
                            c_down[q_p, dr, q_t] += 1.0
                        else:
                            c_mid[q_p, dr, q_t] += 1.0

        def _expand_24(rel_counts: np.ndarray) -> np.ndarray:
            mat = np.zeros((24, 24), dtype=np.float64)
            for rp in range(12):
                for qp in range(2):
                    row = np.zeros(24, dtype=np.float64)
                    for dr in range(12):
                        rn = (rp + dr) % 12
                        for qn in range(2):
                            row[2 * rn + qn] = rel_counts[qp, dr, qn]
                    row /= row.sum()
                    mat[2 * rp + qp] = np.log(np.maximum(row, 1e-9))
            return mat.astype(np.float32)

        log_t_down = _expand_24(c_down)
        log_t_mid = _expand_24(c_mid)
        p_init = np.tile(init_q / init_q.sum(), 12) / 12.0
        log_init = np.log(np.maximum(p_init, 1e-9)).astype(np.float32)
        rel_key_logp = np.log(c_key / c_key.sum(axis=-1, keepdims=True)).astype(np.float32)
        return cls(log_t_down, log_t_mid, log_init, rel_key_logp)

    def soft_melody_key_prior(self, lead_feats: np.ndarray) -> np.ndarray:
        """Compute modulation-safe, chromatics-gated soft key log-prior [T, 24] strictly from melody features."""
        n_slots = len(lead_feats)
        prior = np.zeros((n_slots, 24), dtype=np.float32)
        glob_hist = lead_feats[0, 48:60]
        # Precompute rolled key-relative chord distributions for all 24 keys
        chord_logp_by_key = np.zeros((24, 24), dtype=np.float32)
        for k_tonic in range(12):
            for k_mode in range(2):
                for r in range(12):
                    rel_r = (r - k_tonic) % 12
                    for q in range(2):
                        chord_logp_by_key[2 * k_tonic + k_mode, 2 * r + q] = self.rel_chord_given_key_logp[k_mode, 2 * rel_r + q]

        for t in range(n_slots):
            loc_hist = lead_feats[t, 36:48]
            blended = self.local_key_blend * loc_hist + (1.0 - self.local_key_blend) * glob_hist
            k_dist = estimate_melody_key_distribution(blended)  # [24]
            # Expected log-prior across soft key distribution (centered to 0-mean per slot)
            lp = k_dist @ chord_logp_by_key  # [24]
            lp = lp - float(lp.mean())

            # Chromatic / strong-evidence gate: if melody in slot t uses out-of-key pitches on strong/long notes,
            # attenuate the key prior so genuine modulations / secondary dominants are NEVER blocked!
            top_k = int(k_dist.argmax())
            kt, km = top_k // 2, top_k % 2
            scale = MAJOR_SCALE if km == 0 else MINOR_SCALE
            slot_strong = 0.65 * lead_feats[t, 0:12] + 0.35 * lead_feats[t, 12:24]
            s_tot = float(slot_strong.sum())
            if s_tot > 1e-5:
                in_scale = sum(float(slot_strong[(kt + iv) % 12]) for iv in scale) / s_tot
                chromatic_frac = max(0.0, 1.0 - in_scale)
            else:
                chromatic_frac = 0.0
            gate = max(0.15, 1.0 - 1.5 * chromatic_frac)
            prior[t] = (self.key_weight * gate) * lp
        return prior

    def decode(self, emission_logp_24: np.ndarray, lead_feats: np.ndarray) -> np.ndarray:
        """Viterbi decode [T, 24] log-probabilities -> [T] 24-class chord path."""
        n_slots = len(emission_logp_24)
        # Re-normalize 24-class log-probabilities per slot
        em = emission_logp_24 - np.logaddexp.reduce(emission_logp_24, axis=-1, keepdims=True)
        if self.key_weight > 0.0:
            em = em + self.soft_melody_key_prior(lead_feats)

        dp = em[0] + self.trans_weight * self.log_init
        back = np.zeros((n_slots, 24), dtype=np.int64)
        t_down = self.trans_weight * self.log_trans_downbeat
        t_mid = self.trans_weight * self.log_trans_midbar
        for t in range(1, n_slots):
            tr = t_down if (t % 2 == 0) else t_mid
            scores = dp[:, None] + tr  # [24_prev, 24_next]
            parents = scores.argmax(axis=0)
            dp = scores[parents, np.arange(24)] + em[t]
            back[t] = parents

        path = np.zeros(n_slots, dtype=np.int64)
        path[-1] = int(dp.argmax())
        for t in range(n_slots - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path

    def to_dict(self) -> dict:
        return {
            "log_trans_downbeat": self.log_trans_downbeat.tolist(),
            "log_trans_midbar": self.log_trans_midbar.tolist(),
            "log_init": self.log_init.tolist(),
            "rel_chord_given_key_logp": self.rel_chord_given_key_logp.tolist(),
            "trans_weight": self.trans_weight,
            "key_weight": self.key_weight,
            "local_key_blend": self.local_key_blend,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChordSequenceDecoder":
        return cls(
            np.asarray(d["log_trans_downbeat"], dtype=np.float32),
            np.asarray(d["log_trans_midbar"], dtype=np.float32),
            np.asarray(d["log_init"], dtype=np.float32),
            np.asarray(d["rel_chord_given_key_logp"], dtype=np.float32),
            trans_weight=float(d.get("trans_weight", 0.35)),
            key_weight=float(d.get("key_weight", 0.30)),
            local_key_blend=float(d.get("local_key_blend", 0.65)),
        )


class LeadHarmonyNet(nn.Module):
    """Candidate B: Compact transposition-equivariant contextual BiGRU + relative-pitch chord predictor.

    Input:  [B, T, 72] strictly melody-only features over full songs or long multi-bar contexts.
    Output: root_logits [B, T, 12], chord24_logits [B, T, 24], change_logits [B, T]
    Completely decoupled from BandPlanner.groove (0.0 groove logit drift guaranteed!).
    """

    def __init__(self, in_dim: int = LEAD_FEAT_DIM, hidden: int = 160, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.num_layers = num_layers
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Local 3-slot (1.5-bar) & 7-slot (3.5-bar) dilated depthwise-separable temporal conv before BiGRU
        self.local_conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.mid_conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.conv_norm = nn.LayerNorm(hidden)
        self.gru = nn.GRU(
            hidden, hidden // 2, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

        # Transposition-equivariant relative-pitch scorer (rotates all 5 PC views relative to each root r=0..11)
        roots = torch.arange(12)
        self.register_buffer("rel_idx", (roots[:, None] + roots[None, :]) % 12)  # [12, 12]
        self.rel_scorer = nn.Sequential(
            nn.Linear(60 + 12, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 3),  # [root_bias, maj_bias, min_bias]
        )

        self.root_head = nn.Linear(hidden, 12)
        self.qual_head = nn.Linear(hidden, 24)
        self.change_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T, 72]
        h0 = self.in_proj(x)
        ht = h0.transpose(1, 2)
        hc = F.gelu(self.local_conv(ht)) + F.gelu(self.mid_conv(ht))
        h = self.conv_norm(h0 + hc.transpose(1, 2))
        h_seq, _ = self.gru(h)
        h = self.drop(self.out_norm(h + h_seq))

        # Relative-pitch chord scoring per candidate root r in 0..11
        # Rotate each of the 5 12-dim PC blocks by root r -> [B, T, 12_roots, 60]
        pc_blocks = [x[..., 12 * i : 12 * (i + 1)][..., self.rel_idx] for i in range(5)]
        non_pc = x[..., 60:].unsqueeze(-2).expand(*x.shape[:-1], 12, 12)
        rel_in = torch.cat(pc_blocks + [non_pc], dim=-1)  # [B, T, 12, 72]
        rel_out = self.rel_scorer(rel_in)  # [B, T, 12, 3]

        root_logits = self.root_head(h) + rel_out[..., 0]  # [B, T, 12]
        qual_res = self.qual_head(h).unflatten(-1, (12, 2)) + rel_out[..., 1:3]  # [B, T, 12, 2]
        chord24_logits = (root_logits.unsqueeze(-1) + qual_res).flatten(-2)  # [B, T, 24]
        change_logits = self.change_head(h).squeeze(-1)  # [B, T]
        return root_logits, chord24_logits, change_logits


def save_lead_harmony_checkpoint(
    path: Path,
    model: LeadHarmonyNet,
    *,
    decoder: ChordSequenceDecoder | None = None,
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "in_dim": model.in_dim,
        "hidden": model.hidden,
        "num_layers": model.num_layers,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "decoder": decoder.to_dict() if decoder is not None else None,
        "meta": meta or {},
    }
    torch.save(blob, path)


def load_lead_harmony_checkpoint(path: Path) -> tuple[LeadHarmonyNet, ChordSequenceDecoder | None, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = LeadHarmonyNet(
        in_dim=int(blob.get("in_dim", LEAD_FEAT_DIM)),
        hidden=int(blob.get("hidden", 160)),
        num_layers=int(blob.get("num_layers", 2)),
        dropout=0.0,
    )
    model.load_state_dict(blob["state_dict"])
    model.eval()
    dec = ChordSequenceDecoder.from_dict(blob["decoder"]) if blob.get("decoder") else None
    return model, dec, blob.get("meta", {})


@torch.inference_mode()
def predict_lead_only_harmony_36(
    lead: list[tuple[int, int, int]],
    bars: int,
    model: LeadHarmonyNet,
    decoder: ChordSequenceDecoder | None = None,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict [2*bars] 36-class planner chord sequence strictly from melody notes."""
    feats = extract_lead_slot_features(lead, bars)
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
    _, logits24, _ = model(x)
    logp24 = F.log_softmax(logits24[0], dim=-1).cpu().numpy()
    if decoder is not None:
        path24 = decoder.decode(logp24, feats)
    else:
        path24 = logp24.argmax(axis=-1)
    return chord24_to_36(path24)
