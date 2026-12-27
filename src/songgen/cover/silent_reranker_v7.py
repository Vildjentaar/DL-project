"""V7 Learned Top-3 Chord Reranker strictly for completely silent full bars.

Design guarantees:
- Operates ONLY on `sparse_empty_full_bar` slots (both halves of a 4/4 bar have 0 active melody steps;
  carryover notes from previous bars have active_steps > 0 and are NOT treated as silent).
- Predictions outside `sparse_empty_full_bar` are 100% bit-for-bit identical to V4.
- Uses ONLY V4 log-probs, V4 locked choices, V4 change probabilities, and melody activity geometry.
  NEVER uses bass, backing tracks, reference key, or gold chord labels as inputs.
- 100% C12 transposition-invariant by construction (zero absolute pitch features).
- If V4's boundary decoder picked outside raw top-3, or if the reranker margin does not clear `margin_tau`,
  the locked V4 choice is preserved untouched.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SILENT_RERANK_FEAT_DIM = 114
_MULTIBAR_OFFSETS = (-2, 2, -8, 8, -16, 16)


def _one_hot_12(rel_interval: int) -> np.ndarray:
    v = np.zeros(12, dtype=np.float32)
    if 0 <= rel_interval < 12:
        v[rel_interval] = 1.0
    return v


def extract_silent_top3_spans(
    logp: np.ndarray,
    locked: np.ndarray,
    pchg: np.ndarray,
    active_steps: np.ndarray,
    silent_mask: np.ndarray,
) -> list[dict]:
    """Extract contiguous silent-bar spans with [L, 3, 114] C12-transposition-invariant candidate features.

    Returns a list of span dicts, each with:
      - `slots`: np.ndarray [L] int64 slot indices into the song
      - `candidates`: np.ndarray [L, 3] int64 raw V4 top-3 chord24 indices
      - `locked_idx`: np.ndarray [L] int64 index in {0,1,2} of `locked[t]` inside `candidates[t]`, or -1 if outside top-3
      - `features`: np.ndarray [L, 3, 114] float32 transposition-invariant features
      - `v4_rel_logp`: np.ndarray [L, 3] float32 (`logp[t, c_k] - logp[t, c_0]`)
    """
    n_slots = int(logp.shape[0])
    probs = np.exp(logp)
    # Normalized entropy in [0, 1]
    ent = -(probs * np.clip(logp, -30.0, 0.0)).sum(axis=-1) / np.log(24.0)
    anchors = np.flatnonzero(active_steps > 1e-6)
    song_mean_prob = probs.mean(axis=0)  # [24]
    song_locked_freq = np.bincount(locked, minlength=24).astype(np.float32) / max(1, n_slots)

    # Identify contiguous spans of `silent_mask`
    spans: list[dict] = []
    t = 0
    while t < n_slots:
        if not silent_mask[t]:
            t += 1
            continue
        s0 = t
        while t < n_slots and silent_mask[t]:
            t += 1
        s1 = t  # [s0, s1)
        span_slots = np.arange(s0, s1, dtype=np.int64)
        L = len(span_slots)

        cands = np.argsort(-logp[span_slots], axis=-1, kind="stable")[:, :3].astype(np.int64)  # [L, 3]
        locked_idx = np.full(L, -1, dtype=np.int64)
        feats = np.zeros((L, 3, SILENT_RERANK_FEAT_DIM), dtype=np.float32)
        v4_rel = np.zeros((L, 3), dtype=np.float32)

        for i, sl in enumerate(span_slots):
            sl_i = int(sl)
            c_row = cands[i]
            lk_sl = int(locked[sl_i])
            for k in range(3):
                if int(c_row[k]) == lk_sl:
                    locked_idx[i] = k

            lp0, lp1, lp2 = float(logp[sl_i, c_row[0]]), float(logp[sl_i, c_row[1]]), float(logp[sl_i, c_row[2]])
            top3_mass = float(probs[sl_i, c_row].sum())

            # Nearest active melody anchors strictly before / after sl_i
            a_pos = int(np.searchsorted(anchors, sl_i))
            prev_act = int(anchors[a_pos - 1]) if a_pos > 0 else -1
            next_act = int(anchors[a_pos]) if a_pos < len(anchors) else -1
            d_prev = float(sl_i - prev_act) if prev_act >= 0 else 32.0
            d_next = float(next_act - sl_i) if next_act >= 0 else 32.0

            # Boundary scores from nearest anchors and around sl_i
            p_cur = float(pchg[sl_i])
            p_nxt = float(pchg[sl_i + 1]) if sl_i + 1 < n_slots else 0.0
            p_prv = float(pchg[sl_i - 1]) if sl_i > 0 else 0.0
            if prev_act >= 0 and sl_i > prev_act:
                seg_p = pchg[prev_act + 1 : sl_i + 1]
                max_chg_p, mean_chg_p = float(seg_p.max()), float(seg_p.mean())
            else:
                max_chg_p, mean_chg_p = 1.0, 1.0
            if next_act >= 0 and next_act > sl_i:
                seg_n = pchg[sl_i + 1 : next_act + 1]
                max_chg_n, mean_chg_n = float(seg_n.max()), float(seg_n.mean())
            else:
                max_chg_n, mean_chg_n = 1.0, 1.0
            bar_start = (sl_i // 2) * 2
            bar_int_chg = float(pchg[bar_start + 1]) if bar_start + 1 < n_slots else 0.0

            # Metric & gap geometry (16 dims)
            bar_mod4 = np.zeros(4, dtype=np.float32)
            bar_mod4[(sl_i // 2) % 4] = 1.0
            pos_in_gap = float(i) / float(max(1, L - 1)) if L > 1 else 0.5
            geom = np.array([
                float(sl_i % 2),
                bar_mod4[0], bar_mod4[1], bar_mod4[2], bar_mod4[3],
                float(sl_i) / float(max(1, n_slots - 1)),
                1.0 if prev_act < 0 else 0.0,
                1.0 if next_act < 0 else 0.0,
                1.0 if prev_act >= 0 else 0.0,
                min(1.0, d_prev / 16.0),
                float(np.exp(-d_prev / 4.0)) if prev_act >= 0 else 0.0,
                1.0 if next_act >= 0 else 0.0,
                min(1.0, d_next / 16.0),
                float(np.exp(-d_next / 4.0)) if next_act >= 0 else 0.0,
                min(1.0, float(L) / 16.0),
                pos_in_gap,
            ], dtype=np.float32)

            b_feats = np.array([
                p_cur, p_nxt, p_prv, max_chg_p, mean_chg_p, max_chg_n, mean_chg_n, bar_int_chg,
            ], dtype=np.float32)

            for k in range(3):
                ck = int(c_row[k])
                rk, qk = ck // 2, ck % 2
                lpk = float(logp[sl_i, ck])
                v4_rel[i, k] = lpk - lp0

                # 12 dims: V4 local scores & margins
                score_f = np.array([
                    lpk,
                    float(probs[sl_i, ck]),
                    lpk - lp0,
                    lpk - lp1,
                    lpk - lp2,
                    1.0 if k == 0 else 0.0,
                    1.0 if k == 1 else 0.0,
                    1.0 if k == 2 else 0.0,
                    1.0 if ck == lk_sl else 0.0,
                    float(ent[sl_i]),
                    top3_mass,
                    float(qk),
                ], dtype=np.float32)

                # Helper for neighbor slot relation (16 dims: exact, same_root, same_qual/conf, prob, 12-dim rel interval)
                def _rel_neighbor(nb_sl: int, direction: int, use_conf: bool = False) -> np.ndarray:
                    out_v = np.zeros(16, dtype=np.float32)
                    if 0 <= nb_sl < n_slots:
                        nb_c = int(locked[nb_sl])
                        nb_r, nb_q = nb_c // 2, nb_c % 2
                        out_v[0] = 1.0 if ck == nb_c else 0.0
                        out_v[1] = 1.0 if rk == nb_r else 0.0
                        out_v[2] = float(probs[nb_sl, nb_c]) if use_conf else (1.0 if qk == nb_q else 0.0)
                        out_v[3] = float(probs[nb_sl, ck])
                        rel = (rk - nb_r) % 12 if direction < 0 else (nb_r - rk) % 12
                        out_v[4:16] = _one_hot_12(rel)
                    return out_v

                n_prev1 = _rel_neighbor(sl_i - 1, -1, use_conf=False)
                n_next1 = _rel_neighbor(sl_i + 1, +1, use_conf=False)
                n_prev_act = _rel_neighbor(prev_act, -1, use_conf=True)
                n_next_act = _rel_neighbor(next_act, +1, use_conf=True)

                # Multi-bar harmonic repetition + song prior (14 dims)
                mb = np.zeros(14, dtype=np.float32)
                for oi, off in enumerate(_MULTIBAR_OFFSETS):
                    nb = sl_i + off
                    if 0 <= nb < n_slots:
                        mb[2 * oi] = 1.0 if int(locked[nb]) == ck else 0.0
                        mb[2 * oi + 1] = float(probs[nb, ck])
                mb[12] = float(song_mean_prob[ck])
                mb[13] = float(song_locked_freq[ck])

                feats[i, k] = np.concatenate([score_f, geom, b_feats, n_prev1, n_next1, n_prev_act, n_next_act, mb])

        spans.append({
            "slots": span_slots,
            "candidates": cands,
            "locked_idx": locked_idx,
            "features": feats,
            "v4_rel_logp": v4_rel,
        })
    return spans


class SilentBarTop3RerankerNet(nn.Module):
    """Compact shared-weight top-3 candidate scorer + span BiGRU + optional chord-change boundary auxiliary head."""

    def __init__(
        self,
        in_dim: int = SILENT_RERANK_FEAT_DIM,
        d_model: int = 48,
        dropout: float = 0.25,
        use_change_head: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.use_change_head = use_change_head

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
        self.span_gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.gru_norm = nn.LayerNorm(d_model)
        self.cand_mix2 = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.score_head = nn.Linear(d_model, 1)
        # Learnable positive residual weight on V4 relative log-prob (starts at 1.0 -> near-V4 init!)
        self.v4_scale = nn.Parameter(torch.tensor(1.0))

        if use_change_head:
            self.change_head = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        else:
            self.change_head = None

    def _mix_cands(self, h: torch.Tensor, layer: nn.Module) -> torch.Tensor:
        h_mean = h.mean(dim=2, keepdim=True)
        h_max = h.max(dim=2, keepdim=True).values
        return h + layer(torch.cat([h, h - h_mean, h - h_max], dim=-1))

    def forward(self, x: torch.Tensor, v4_rel_logp: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: [B, L, 3, F], v4_rel_logp: [B, L, 3]
        b, l, k, _ = x.shape
        h = self.in_mlp(x)
        h = self._mix_cands(h, self.cand_mix1)

        # Temporal BiGRU over each candidate stream along the contiguous silent span
        h_seq = h.permute(0, 2, 1, 3).reshape(b * k, l, self.d_model)
        h_g, _ = self.span_gru(h_seq)
        h = self.gru_norm(h + h_g.reshape(b, k, l, self.d_model).permute(0, 2, 1, 3))
        h = self._mix_cands(h, self.cand_mix2)

        rank_logits = self.v4_scale * v4_rel_logp + self.score_head(h).squeeze(-1)  # [B, L, 3]
        out: dict[str, torch.Tensor] = {"rank_logits": rank_logits}
        if self.change_head is not None:
            h_mean = h.mean(dim=2)
            h_max = h.max(dim=2).values
            h_prev = torch.cat([h_mean[:, :1, :], h_mean[:, :-1, :]], dim=1)
            dh = (h_mean - h_prev).abs()
            out["change_logits"] = self.change_head(torch.cat([h_mean, h_max, dh], dim=-1)).squeeze(-1)  # [B, L]
        return out


@torch.inference_mode()
def apply_silent_reranker_to_song(
    model: SilentBarTop3RerankerNet,
    spans: list[dict],
    locked: np.ndarray,
    silent_mask: np.ndarray,
    device: torch.device,
    *,
    margin_tau: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Apply trained reranker ONLY to eligible silent-bar slots; return chord24 predictions & diagnostics."""
    model.eval()
    pred = locked.copy()
    n_intervened = 0
    n_outside_top3_preserved = 0
    aux_chg_probs: dict[int, float] = {}

    for sp in spans:
        x = torch.from_numpy(sp["features"]).unsqueeze(0).to(device)
        vr = torch.from_numpy(sp["v4_rel_logp"]).unsqueeze(0).to(device)
        out = model(x, vr)
        probs = F.softmax(out["rank_logits"][0], dim=-1).cpu().numpy()  # [L, 3]
        chg_p = torch.sigmoid(out["change_logits"][0]).cpu().numpy() if "change_logits" in out else None

        slots = sp["slots"]
        cands = sp["candidates"]
        lk_idx = sp["locked_idx"]
        for i, sl in enumerate(slots):
            sl_i = int(sl)
            if chg_p is not None:
                aux_chg_probs[sl_i] = float(chg_p[i])
            li = int(lk_idx[i])
            if li < 0:
                # V4 boundary decoder chose outside raw top-3 -> ALWAYS preserve V4 decision!
                n_outside_top3_preserved += 1
                continue
            best_k = int(np.argmax(probs[i]))
            if best_k != li and (float(probs[i, best_k]) - float(probs[i, li])) >= margin_tau:
                pred[sl_i] = int(cands[i, best_k])
                n_intervened += 1

    # Hard invariant: NEVER modify any slot outside silent_mask!
    assert np.array_equal(pred[~silent_mask], locked[~silent_mask]), "Reranker altered a non-silent slot!"
    return pred, {
        "n_intervened": n_intervened,
        "n_outside_top3_preserved": n_outside_top3_preserved,
        "aux_chg_probs": aux_chg_probs,
    }


def save_silent_reranker_checkpoint(path: Path, model: SilentBarTop3RerankerNet, *, margin_tau: float, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "SilentBarTop3RerankerNet",
            "arch_kwargs": {
                "in_dim": model.in_dim,
                "d_model": model.d_model,
                "dropout": 0.0,
                "use_change_head": model.use_change_head,
            },
            "margin_tau": float(margin_tau),
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        path,
    )


def load_silent_reranker_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("arch") == "LongGapPhraseBridgeNet":
        from .long_gap_harmony_v8 import LongGapPhraseBridgeNet

        model = LongGapPhraseBridgeNet(**blob["arch_kwargs"])
    else:
        model = SilentBarTop3RerankerNet(**blob["arch_kwargs"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def compute_lead_slot_activity_and_silent_bars(
    lead: list[tuple[int, int, int]],
    bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-half-bar active melody steps and genuine full-bar silence mask.

    A bar is marked silent (`sparse_empty_full_bar`) ONLY when BOTH half-bar slots have strictly
    zero active melody coverage (carryover notes from a previous bar count as active and are NOT silent).
    """
    from .band_plan import STEPS

    n_slots = max(1, int(bars) * 2)
    active_steps = np.zeros(n_slots, dtype=np.float32)
    max_step = n_slots * STEPS
    for pos, _pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0 = max(0, int(pos))
        p1 = min(max_step, int(pos + dur))
        s0 = p0 // STEPS
        s1 = (p1 - 1) // STEPS
        for sl in range(s0, s1 + 1):
            sl_start = sl * STEPS
            sl_end = sl_start + STEPS
            ov = min(p1, sl_end) - max(p0, sl_start)
            if ov > 0:
                active_steps[sl] += float(ov)

    silent_mask = np.zeros(n_slots, dtype=bool)
    for b in range(n_slots // 2):
        if active_steps[2 * b] <= 1e-6 and active_steps[2 * b + 1] <= 1e-6:
            silent_mask[2 * b] = True
            silent_mask[2 * b + 1] = True
    return active_steps, silent_mask


@torch.inference_mode()
def predict_v4_with_v7_harmony_36(
    lead: list[tuple[int, int, int]],
    bars: int,
    v4_model: nn.Module,
    v4_blob: dict,
    v7_model: SilentBarTop3RerankerNet,
    v7_blob: dict,
    *,
    device: torch.device | None = None,
    margin_tau: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Run V4 lead-only harmony followed by V7 reranker strictly on genuine full silent bars."""
    from .lead_harmony import chord24_to_36
    from .lead_harmony_v4 import boundary_guided_rerank, extract_lead_v4_full_features, slice_feature_mode

    full_f = extract_lead_v4_full_features(lead, bars)
    feats = slice_feature_mode(full_f, v4_blob["feature_mode"])
    dev = device or next(v4_model.parameters()).device
    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
    out = v4_model(x)
    logp24 = F.log_softmax(out["chord24_logits"][0], dim=-1).cpu().numpy()
    p_chg = torch.sigmoid(out["change_logits"][0]).cpu().numpy() if "change_logits" in out else np.zeros(len(logp24), dtype=np.float32)
    rcfg = v4_blob.get("rerank_cfg")
    if rcfg is not None:
        locked24 = boundary_guided_rerank(logp24, p_chg, **rcfg)
    else:
        locked24 = logp24.argmax(axis=-1)

    active_steps, silent_mask = compute_lead_slot_activity_and_silent_bars(lead, bars)
    if v7_blob.get("arch") == "LongGapPhraseBridgeNet":
        from .long_gap_harmony_v8 import extract_long_gap_top3_spans

        spans = extract_long_gap_top3_spans(logp24, locked24, p_chg, active_steps, silent_mask, lead)
    else:
        spans = extract_silent_top3_spans(logp24, locked24, p_chg, active_steps, silent_mask)
    tau = float(v7_blob.get("margin_tau", 0.05) if margin_tau is None else margin_tau)
    v7_dev = next(v7_model.parameters()).device
    pred24, diag = apply_silent_reranker_to_song(
        v7_model, spans, locked24, silent_mask, v7_dev, margin_tau=tau
    )
    changed_outside = int(np.sum(pred24[~silent_mask] != locked24[~silent_mask]))
    assert changed_outside == 0, "V7 modified a non-silent slot!"
    info = {
        "n_slots": int(len(pred24)),
        "n_silent_full_bar_slots": int(silent_mask.sum()),
        "n_silent_spans": int(len(spans)),
        "n_intervened": int(diag["n_intervened"]),
        "n_outside_top3_preserved": int(diag["n_outside_top3_preserved"]),
        "changed_outside_silent_bars": changed_outside,
        "margin_tau": tau,
        "v4_pred24": [int(c) for c in locked24],
        "v7_pred24": [int(c) for c in pred24],
    }
    return chord24_to_36(pred24), info
