"""Stage 3 & 4: GPU Smoke, Controlled Ablations (A vs B vs C), 3-Seed Verification, and Promotion Audit.

Strictly obeys protocol:
- Base checkpoint: `band_planner_v2b_s202.pt` (harmony strictly frozen; max logit diff == 0.0 verified).
- Training data: `clean_band_v2` labeled train (`6,259` windows; `639,232` full + `161,920` drumless partial steps).
- Selection split: `VAL_DEV` (`302` windows, `23` artist components, `70` songs).
- Holdout check split: `VAL_HOLD` (`311` windows, `19` artist components, `76` songs; derived from prior val — NOT a new independent test set).
- `test_internal`, `48` screened, `POP909`/`RWC-Pop`, and team final set are 100% CLOSED and UNTOUCHED.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from songgen.cover.band_plan import STYLES
from songgen.cover.band_planner_v2 import BandPlannerV2
from songgen.cover.band_train import transpose_pitch
from songgen.cover.joint_groove import (
    BGK_BIT_ORDER,
    BGK_STATE_BITS,
    BGK_STATE_LABELS,
    BandPlannerV2Joint,
    configure_v2b_trainability,
    decode_joint_bgk_argmax,
    independent_bgk_bce_loss,
    joint_bgk_loss,
    marginalize_joint_probs8,
    save_joint_groove_checkpoint,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
NPZ_PATH = ROOT / "outputs/clean_band_v2/dataset/band_data.npz"
WIN_PATH = ROOT / "outputs/clean_band_v2/dataset/windows.json"
V2B_CKPT = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b/checkpoints/band_planner_v2b_s202.pt"
OUT_DIR = ROOT / "outputs/arrangement_joint_groove_v1"
CKPT_DIR = OUT_DIR / "checkpoints"
SPLIT_JSON = OUT_DIR / "val_dev_hold_split.json"
AUDIT_JSON = OUT_DIR / "stage1_data_audit.json"

ROLE_NAMES = ("bass", "guitar", "kick", "snare", "hi_hat")
SEEDS = (42, 101, 202)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def load_v2b_base(device: torch.device) -> tuple[BandPlannerV2, list[float], dict]:
    blob = torch.load(V2B_CKPT, map_location="cpu", weights_only=True)
    m = BandPlannerV2(
        d_root=int(blob["d_root"]),
        d_step=int(blob["d_step"]),
        dropout=0.0,
        conditioned=bool(blob.get("conditioned", True)),
        use_slot_attn=bool(blob.get("use_slot_attn", True)),
    )
    m.load_state_dict(blob["state_dict"])
    m = m.to(device).eval()
    thr = [float(v) for v in blob["groove_thresholds"]]
    return m, thr, blob


def _prf(tp: int, pred: int, ref: int) -> dict:
    p = tp / max(1, pred)
    r = tp / max(1, ref)
    f1 = (2 * tp) / max(1, pred + ref)
    return {
        "f1": round(float(f1), 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "tp": int(tp),
        "fp": int(pred - tp),
        "fn": int(ref - tp),
        "predicted": int(pred),
        "reference": int(ref),
        "pred_over_ref": round(float(pred / max(1, ref)), 4),
    }


def evaluate_binary_predictions(
    pred_bin: np.ndarray,
    gold_groove: np.ndarray,
    window_songs: list[str] | None = None,
) -> dict:
    """Comprehensive evaluation on exact same valid steps.

    pred_bin: [N, 16, 5, 8] bool/0-1 predictions
    gold_groove: [N, 16, 5, 8] float in {-1, 0, 1}
    """
    N = pred_bin.shape[0]
    p = (pred_bin > 0).transpose(0, 1, 3, 2).reshape(N, 128, 5)
    g = gold_groove.transpose(0, 1, 3, 2).reshape(N, 128, 5)
    obs = g >= 0.0
    y = g > 0.0

    # Overall 5-role individual attack F1
    tp_all = int((p & y & obs).sum())
    pr_all = int((p & obs).sum())
    rf_all = int((y & obs).sum())
    indiv = _prf(tp_all, pr_all, rf_all)

    # Per-role metrics
    roles = {}
    for r_i, r_nm in enumerate(ROLE_NAMES):
        m = obs[..., r_i]
        roles[r_nm] = _prf(
            int((p[..., r_i] & y[..., r_i] & m).sum()),
            int((p[..., r_i] & m).sum()),
            int((y[..., r_i] & m).sum()),
        )

    # Joint pair metrics (strictly on steps where BOTH roles are observed!)
    pairs = {}
    for p_nm, i1, i2 in (("guitar_bass", 1, 0), ("bass_kick", 0, 2)):
        m = obs[..., i1] & obs[..., i2]
        pr_j = p[..., i1] & p[..., i2] & m
        rf_j = y[..., i1] & y[..., i2] & m
        pairs[p_nm] = _prf(int((pr_j & rf_j).sum()), int(pr_j.sum()), int(rf_j.sum()))

    # 3-way (111) & 8-combination class support + macro F1 (strictly on fully observed steps n_obs == 3!)
    m3 = obs[..., 0] & obs[..., 1] & obs[..., 2]
    pr_111 = p[..., 0] & p[..., 1] & p[..., 2] & m3
    rf_111 = y[..., 0] & y[..., 1] & y[..., 2] & m3
    pairs["all3_111"] = _prf(int((pr_111 & rf_111).sum()), int(pr_111.sum()), int(rf_111.sum()))

    p_st = (4 * p[..., 0].astype(np.int64) + 2 * p[..., 1].astype(np.int64) + p[..., 2].astype(np.int64))[m3]
    y_st = (4 * y[..., 0].astype(np.int64) + 2 * y[..., 1].astype(np.int64) + y[..., 2].astype(np.int64))[m3]
    state8 = {}
    f1s = []
    for c in range(8):
        tp_c = int(((p_st == c) & (y_st == c)).sum())
        pr_c = int((p_st == c).sum())
        rf_c = int((y_st == c).sum())
        d = _prf(tp_c, pr_c, rf_c)
        state8[BGK_STATE_LABELS[c]] = d
        if rf_c > 0:
            f1s.append(d["f1"])
    state8_summary = {
        "n_fully_observed_steps": int(m3.sum()),
        "accuracy": round(float((p_st == y_st).mean()), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_state": state8,
    }

    out = {
        "individual": indiv,
        "roles": roles,
        "pairs": pairs,
        "state8": state8_summary,
    }

    # Optional song-level metrics (for paired song bootstrap!)
    if window_songs is not None:
        by_song: dict[str, list[int]] = defaultdict(list)
        for idx, sid in enumerate(window_songs):
            by_song[sid].append(idx)
        per_song = {}
        for sid, idxs in sorted(by_song.items()):
            ps, gs = p[idxs], g[idxs]
            os_, ys_ = gs >= 0.0, gs > 0.0
            m_gb = os_[..., 1] & os_[..., 0]
            m_bk = os_[..., 0] & os_[..., 2]
            per_song[sid] = {
                "n_windows": len(idxs),
                "indiv_f1": round(2 * int((ps & ys_ & os_).sum()) / max(1, int((ps & os_).sum()) + int((ys_ & os_).sum())), 4),
                "gb_f1": round(2 * int((ps[..., 1] & ps[..., 0] & ys_[..., 1] & ys_[..., 0] & m_gb).sum()) / max(1, int((ps[..., 1] & ps[..., 0] & m_gb).sum()) + int((ys_[..., 1] & ys_[..., 0] & m_gb).sum())), 4),
                "bk_f1": round(2 * int((ps[..., 0] & ps[..., 2] & ys_[..., 0] & ys_[..., 2] & m_bk).sum()) / max(1, int((ps[..., 0] & ps[..., 2] & m_bk).sum()) + int((ys_[..., 0] & ys_[..., 2] & m_bk).sum())), 4),
            }
        out["per_song"] = per_song
    return out


def paired_song_bootstrap_groove(base_per_song: dict, cand_per_song: dict, *, n_boot: int = 1000, seed: int = 42) -> dict:
    sids = sorted(set(base_per_song.keys()) & set(cand_per_song.keys()))
    rng = np.random.default_rng(seed)
    res = {"n_songs": len(sids), "n_boot": n_boot}
    for key in ("indiv_f1", "gb_f1", "bk_f1"):
        b = np.array([base_per_song[s][key] for s in sids], dtype=np.float64)
        c = np.array([cand_per_song[s][key] for s in sids], dtype=np.float64)
        diff = c - b
        wins = int((diff > 1e-6).sum())
        losses = int((diff < -1e-6).sum())
        ties = len(sids) - wins - losses
        boot_means = []
        for _ in range(n_boot):
            ix = rng.integers(0, len(sids), size=len(sids))
            boot_means.append(float(diff[ix].mean()))
        bm = np.array(boot_means)
        res[key] = {
            "mean_delta": round(float(diff.mean()), 4),
            "ci95_lo": round(float(np.percentile(bm, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(bm, 97.5)), 4),
            "p_gt_0": round(float((bm > 0).mean()), 4),
            "wins_losses_ties": [wins, losses, ties],
        }
    return res


@torch.inference_mode()
def predict_model(
    model: nn.Module,
    x: torch.Tensor,
    style: torch.Tensor,
    thresholds: list[float],
    *,
    batch_size: int = 64,
    decode_mode: str = "marginal",
    is_joint_wrapper: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (chords_logits [N,16,36], pred_bin [N,16,5,8], probs8_or_none [N,16,8,8])."""
    model.eval()
    ch_list, pb_list, p8_list = [], [], []
    thr_t = torch.tensor(thresholds, device=x.device, dtype=torch.float32).view(1, 1, 5, 1)
    for xb, sb in zip(x.split(batch_size), style.split(batch_size)):
        if is_joint_wrapper:
            ch, base_g, head_l = model.forward_all(xb, sb)
            ch_list.append(ch.cpu().numpy())
            if model.head_type == "indep3":
                g5 = base_g.clone()
                g5[:, :, :3, :] = head_l
                pb = (torch.sigmoid(g5) >= thr_t).cpu().numpy()
                pb_list.append(pb)
            else:
                probs8 = F.softmax(head_l, dim=2)  # [B, 16, 8_states, 8_steps]
                p8_list.append(probs8.cpu().numpy())
                probs8_t = probs8.permute(0, 1, 3, 2)  # [B, 16, 8_steps, 8_states]
                pb_sn_hh = (torch.sigmoid(base_g[:, :, 3:, :]) >= thr_t[:, :, 3:, :])
                if decode_mode == "joint_argmax":
                    pb_bgk = (decode_joint_bgk_argmax(probs8_t) > 0.5).permute(0, 1, 3, 2)
                else:
                    marg = marginalize_joint_probs8(probs8_t).permute(0, 1, 3, 2)
                    pb_bgk = marg >= thr_t[:, :, :3, :]
                pb = torch.cat([pb_bgk, pb_sn_hh], dim=2).cpu().numpy()
                pb_list.append(pb)
        else:
            ch, g5 = model(xb, sb)
            ch_list.append(ch.cpu().numpy())
            pb_list.append((torch.sigmoid(g5) >= thr_t).cpu().numpy())
    ch_all = np.concatenate(ch_list, axis=0)
    pb_all = np.concatenate(pb_list, axis=0)
    p8_all = np.concatenate(p8_list, axis=0) if p8_list else None
    return ch_all, pb_all, p8_all


@torch.inference_mode()
def check_harmony_and_c12_invariance(
    model: BandPlannerV2Joint,
    base_chords: np.ndarray,
    x_sample: torch.Tensor,
    style_sample: torch.Tensor,
    thresholds: list[float],
    decode_mode: str,
) -> dict:
    ch_new, pb0, p8_0 = predict_model(model, x_sample, style_sample, thresholds, decode_mode=decode_mode, is_joint_wrapper=True)
    harm_max_diff = float(np.max(np.abs(ch_new - base_chords)))
    max_p_diff = 0.0
    min_bit_agree = 1.0
    for sh in (3, 7):
        _, pbs, p8_s = predict_model(model, transpose_pitch(x_sample, sh), style_sample, thresholds, decode_mode=decode_mode, is_joint_wrapper=True)
        agree = float((pb0 == pbs).mean())
        min_bit_agree = min(min_bit_agree, agree)
        if p8_0 is not None and p8_s is not None:
            max_p_diff = max(max_p_diff, float(np.max(np.abs(p8_0 - p8_s))))
    return {
        "harmony_max_logit_diff": harm_max_diff,
        "c12_max_prob_diff": round(max_p_diff, 6),
        "c12_min_bit_agreement": round(min_bit_agree, 6),
    }


def train_candidate(
    run_name: str,
    train_x: torch.Tensor,
    train_g: torch.Tensor,
    train_st: torch.Tensor,
    dev_x: torch.Tensor,
    dev_g: torch.Tensor,
    dev_st: torch.Tensor,
    dev_songs: list[str],
    base_thresholds: list[float],
    device: torch.device,
    *,
    head_type: str,
    use_partial: bool = True,
    class_weights: torch.Tensor | None = None,
    unfreeze_last_groove_block: bool = False,
    seed: int = 42,
    epochs: int = 24,
    batch_size: int = 64,
    lr_head: float = 1.5e-3,
    lr_base: float = 1.5e-4,
    patience: int = 6,
    decode_select_mode: str = "marginal",
    save_path: Path | None = None,
) -> tuple[BandPlannerV2Joint, dict]:
    """Train Condition B (`indep3`) or C (`joint8`) with IDENTICAL seed, batch order, and budget."""
    base, _, _ = load_v2b_base(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = BandPlannerV2Joint(
        base, head_type=head_type, head_hidden=96, head_dropout=0.20, decode_mode=decode_select_mode
    ).to(device)
    configure_v2b_trainability(model.base, unfreeze_last_groove_block=unfreeze_last_groove_block)

    head_params = list(model.bgk_head.parameters())
    base_params = [p for p in model.base.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": lr_head}]
    if base_params:
        param_groups.append({"params": base_params, "lr": lr_base})

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(param_groups, weight_decay=2.0e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_head * 0.05)

    style_counts = torch.bincount(train_st, minlength=len(STYLES))
    style_weights = torch.clamp((style_counts[STYLES["rock"]] / style_counts.clamp_min(1)).sqrt(), 1.0, 4.0)
    style_weights[STYLES["unknown"]] = 1.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    dev_g_np = dev_g.cpu().numpy()
    best_sel = -1.0
    best_ep = 0
    best_state = deepcopy(model.state_dict())
    no_imp = 0
    history = []
    t0 = time.perf_counter()

    # Exact deterministic batch order generator (identical across B and C for same seed!)
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed + 1000)

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss_sum = 0.0
        ep_batches = 0
        ep_counts = {"full_steps": 0, "partial_steps": 0, "unobserved_steps": 0, "active_steps": 0}
        perm = torch.randperm(len(train_x), generator=g_gen, device=device)
        for ids in perm.split(batch_size):
            xb = train_x[ids]
            gb = train_g[ids]
            sb = train_st[ids]
            shift = int(rng.integers(0, 12))
            xb = transpose_pitch(xb, shift)
            sw = style_weights[sb]

            opt.zero_grad(set_to_none=True)
            _, base_g, head_l = model.forward_all(xb, sb)
            if head_type == "joint8":
                loss, cnt = joint_bgk_loss(
                    head_l, gb[:, :, :3, :], use_partial=use_partial,
                    class_weights=class_weights, sample_weights=sw,
                )
            else:
                loss, cnt = independent_bgk_bce_loss(head_l, gb[:, :, :3, :], sample_weights=sw)

            # When unfreezing the last groove block, keep snare+hi_hat (roles 3,4) anchored with BCE!
            if unfreeze_last_groove_block:
                obs_sh = gb[:, :, 3:, :] >= 0.0
                bce_sh = F.binary_cross_entropy_with_logits(
                    base_g[:, :, 3:, :].float(), gb[:, :, 3:, :].clamp_min(0.0).float(), reduction="none"
                )
                w_sh = obs_sh.float() * sw.view(-1, 1, 1, 1)
                loss = loss + 0.5 * (bce_sh * w_sh).sum() / w_sh.sum().clamp_min(1.0)

            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

            ep_loss_sum += float(loss.item())
            ep_batches += 1
            for k in ep_counts:
                ep_counts[k] += cnt[k]
        sched.step()

        # Evaluate on VAL_DEV (both marginal and joint_argmax if joint8)
        _, pb_m, _ = predict_model(model, dev_x, dev_st, base_thresholds, decode_mode="marginal", is_joint_wrapper=True)
        ev_m = evaluate_binary_predictions(pb_m, dev_g_np)
        sel_m = 0.40 * ev_m["individual"]["f1"] + 0.30 * ev_m["pairs"]["guitar_bass"]["f1"] + 0.30 * ev_m["pairs"]["bass_kick"]["f1"]
        rec = {
            "epoch": ep,
            "train_loss": round(ep_loss_sum / max(1, ep_batches), 4),
            "dev_marg_indiv_f1": ev_m["individual"]["f1"],
            "dev_marg_gb_f1": ev_m["pairs"]["guitar_bass"]["f1"],
            "dev_marg_bk_f1": ev_m["pairs"]["bass_kick"]["f1"],
            "dev_marg_st8_macro": ev_m["state8"]["macro_f1"],
            "dev_sel_marg": round(sel_m, 5),
        }
        sel = sel_m
        if head_type == "joint8":
            _, pb_a, _ = predict_model(model, dev_x, dev_st, base_thresholds, decode_mode="joint_argmax", is_joint_wrapper=True)
            ev_a = evaluate_binary_predictions(pb_a, dev_g_np)
            sel_a = 0.40 * ev_a["individual"]["f1"] + 0.30 * ev_a["pairs"]["guitar_bass"]["f1"] + 0.30 * ev_a["pairs"]["bass_kick"]["f1"]
            rec["dev_argm_indiv_f1"] = ev_a["individual"]["f1"]
            rec["dev_argm_gb_f1"] = ev_a["pairs"]["guitar_bass"]["f1"]
            rec["dev_argm_bk_f1"] = ev_a["pairs"]["bass_kick"]["f1"]
            rec["dev_argm_st8_macro"] = ev_a["state8"]["macro_f1"]
            rec["dev_sel_argm"] = round(sel_a, 5)
            sel = sel_a if decode_select_mode == "joint_argmax" else sel_m
        history.append(rec)

        if sel > best_sel + 1e-5:
            best_sel = sel
            best_ep = ep
            best_state = deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    model.load_state_dict(best_state)
    model.eval()

    ckpt_sha = None
    if save_path is not None:
        save_joint_groove_checkpoint(
            save_path, model, groove_thresholds=base_thresholds,
            meta={"run_name": run_name, "seed": seed, "best_epoch": best_ep, "head_type": head_type,
                  "use_partial": use_partial, "unfreeze_last_groove_block": unfreeze_last_groove_block},
        )
        ckpt_sha = sha256_file(save_path)

    info = {
        "run_name": run_name,
        "seed": seed,
        "head_type": head_type,
        "use_partial": use_partial,
        "class_weighted": class_weights is not None,
        "unfreeze_last_groove_block": unfreeze_last_groove_block,
        "trainable_params": n_trainable,
        "epochs_budget": epochs,
        "epochs_ran": len(history),
        "best_epoch": best_ep,
        "lr_head": lr_head,
        "lr_base": (lr_base if unfreeze_last_groove_block else 0.0),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "train_step_counts_per_epoch": ep_counts,
        "history_tail": history[-4:],
        "still_improving_at_end": (best_ep >= len(history) - 1) and (len(history) == epochs),
        "checkpoint": str(save_path) if save_path else None,
        "checkpoint_sha256": ckpt_sha,
    }
    return model, info


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_obj = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    audit_obj = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    windows = json.loads(WIN_PATH.read_text(encoding="utf-8"))

    with np.load(NPZ_PATH) as ds:
        x_np = ds["x"]
        g_np = ds["groove"]
        sp_np = ds["split"]
        st_np = ds["style"]

    # Labeled train (6,259) + existing val (613 -> VAL_DEV 302, VAL_HOLD 311); test split NEVER loaded!
    tr_idx = np.flatnonzero((sp_np == 0) & (st_np != STYLES["unknown"]))
    val_global = np.flatnonzero(sp_np == 1)
    dev_idx = val_global[split_obj["val_dev_local_indices"]]
    hold_idx = val_global[split_obj["val_hold_local_indices"]]

    train_x = torch.as_tensor(x_np[tr_idx], device=device)
    train_g = torch.as_tensor(g_np[tr_idx], device=device)
    train_st = torch.as_tensor(st_np[tr_idx], device=device)

    dev_x = torch.as_tensor(x_np[dev_idx], device=device)
    dev_g = torch.as_tensor(g_np[dev_idx], device=device)
    dev_st = torch.as_tensor(st_np[dev_idx], device=device)
    dev_songs = [windows[int(i)]["md5"] for i in dev_idx]

    hold_x = torch.as_tensor(x_np[hold_idx], device=device)
    hold_g = torch.as_tensor(g_np[hold_idx], device=device)
    hold_st = torch.as_tensor(st_np[hold_idx], device=device)
    hold_songs = [windows[int(i)]["md5"] for i in hold_idx]

    mild_cw = torch.tensor(
        [audit_obj["train_only_class_weights_mild_inv_sqrt"][s] for s in BGK_STATE_LABELS],
        dtype=torch.float32, device=device,
    )

    # ---- Condition A: Frozen V2b Baseline ----
    base_v2b, base_thr, _ = load_v2b_base(device)
    ch_dev_base, pb_dev_A, _ = predict_model(base_v2b, dev_x, dev_st, base_thr, is_joint_wrapper=False)
    ch_hold_base, pb_hold_A, _ = predict_model(base_v2b, hold_x, hold_st, base_thr, is_joint_wrapper=False)
    ev_dev_A = evaluate_binary_predictions(pb_dev_A, g_np[dev_idx], dev_songs)
    ev_hold_A = evaluate_binary_predictions(pb_hold_A, g_np[hold_idx], hold_songs)
    print(
        f"[A Frozen V2b] DEV : ind={ev_dev_A['individual']['f1']} gb={ev_dev_A['pairs']['guitar_bass']['f1']} bk={ev_dev_A['pairs']['bass_kick']['f1']} s8={ev_dev_A['state8']['macro_f1']} pred={ev_dev_A['individual']['predicted']}\n"
        f"[A Frozen V2b] HOLD: ind={ev_hold_A['individual']['f1']} gb={ev_hold_A['pairs']['guitar_bass']['f1']} bk={ev_hold_A['pairs']['bass_kick']['f1']} s8={ev_hold_A['state8']['macro_f1']} pred={ev_hold_A['individual']['predicted']}",
        flush=True,
    )

    # ---- Step 3.1: Small Smoke Test (2 epochs) ----
    m_sm, sm_info = train_candidate(
        "smoke_2ep_joint8", train_x[:512], train_g[:512], train_st[:512],
        dev_x, dev_g, dev_st, dev_songs, base_thr, device,
        head_type="joint8", use_partial=True, unfreeze_last_groove_block=False, seed=42, epochs=2, save_path=None,
    )
    sm_inv = check_harmony_and_c12_invariance(m_sm, ch_dev_base, dev_x, dev_st, base_thr, "marginal")
    print(f"[Smoke 2ep] {sm_info['elapsed_s']}s {sm_info['peak_vram_mb']}MB counts={sm_info['train_step_counts_per_epoch']} inv={sm_inv}", flush=True)
    assert sm_inv["harmony_max_logit_diff"] == 0.0

    # ---- Step 3.2: Round 1 DEV Ablations (Head-Only, seed=42, identical budget/batch order) ----
    ablations = {}
    abl_specs = [
        ("B_head_indep3", dict(head_type="indep3", use_partial=True, class_weights=None, unfreeze_last_groove_block=False, decode_select_mode="marginal")),
        ("C1_head_joint8_full_only", dict(head_type="joint8", use_partial=False, class_weights=None, unfreeze_last_groove_block=False, decode_select_mode="marginal")),
        ("C2_head_joint8_partial_marg", dict(head_type="joint8", use_partial=True, class_weights=None, unfreeze_last_groove_block=False, decode_select_mode="marginal")),
        ("C3_head_joint8_partial_weighted", dict(head_type="joint8", use_partial=True, class_weights=mild_cw, unfreeze_last_groove_block=False, decode_select_mode="marginal")),
    ]
    for aname, kw in abl_specs:
        m_a, info_a = train_candidate(
            aname, train_x, train_g, train_st, dev_x, dev_g, dev_st, dev_songs, base_thr, device,
            seed=42, epochs=24, lr_head=1.5e-3, patience=6, save_path=None, **kw,
        )
        inv_a = check_harmony_and_c12_invariance(m_a, ch_dev_base, dev_x, dev_st, base_thr, "marginal")
        assert inv_a["harmony_max_logit_diff"] == 0.0
        _, pb_dm, _ = predict_model(m_a, dev_x, dev_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        ev_dm = evaluate_binary_predictions(pb_dm, g_np[dev_idx], dev_songs)
        entry = {"train": info_a, "invariance": inv_a, "dev_marginal": ev_dm}
        msg = (
            f"[{aname:32s}] ep={info_a['best_epoch']:2d}/{info_a['epochs_ran']:2d} {info_a['elapsed_s']:5.1f}s | "
            f"DEV-marg: ind={ev_dm['individual']['f1']} gb={ev_dm['pairs']['guitar_bass']['f1']}(P={ev_dm['pairs']['guitar_bass']['precision']}/R={ev_dm['pairs']['guitar_bass']['recall']}) "
            f"bk={ev_dm['pairs']['bass_kick']['f1']}(P={ev_dm['pairs']['bass_kick']['precision']}/R={ev_dm['pairs']['bass_kick']['recall']}) s8={ev_dm['state8']['macro_f1']} pred={ev_dm['individual']['predicted']}"
        )
        if kw["head_type"] == "joint8":
            _, pb_da, _ = predict_model(m_a, dev_x, dev_st, base_thr, decode_mode="joint_argmax", is_joint_wrapper=True)
            ev_da = evaluate_binary_predictions(pb_da, g_np[dev_idx], dev_songs)
            entry["dev_joint_argmax"] = ev_da
            msg += (
                f"\n{'':34s} | DEV-argm: ind={ev_da['individual']['f1']} gb={ev_da['pairs']['guitar_bass']['f1']}(P={ev_da['pairs']['guitar_bass']['precision']}/R={ev_da['pairs']['guitar_bass']['recall']}) "
                f"bk={ev_da['pairs']['bass_kick']['f1']}(P={ev_da['pairs']['bass_kick']['precision']}/R={ev_da['pairs']['bass_kick']['recall']}) s8={ev_da['state8']['macro_f1']} pred={ev_da['individual']['predicted']}"
            )
        print(msg, flush=True)
        ablations[aname] = entry

    # ---- Step 3.3: Round 2 Last-Groove-Block Unfreeze Comparison on DEV (seed=42, low LR, harmony frozen!) ----
    # Pick best joint8 training recipe on DEV across both decode modes first
    def _dev_score(ev: dict) -> float:
        return 0.40 * ev["individual"]["f1"] + 0.30 * ev["pairs"]["guitar_bass"]["f1"] + 0.30 * ev["pairs"]["bass_kick"]["f1"]

    best_r1_c = None
    best_r1_sc = -1.0
    for aname in ("C1_head_joint8_full_only", "C2_head_joint8_partial_marg", "C3_head_joint8_partial_weighted"):
        for dmode, dkey in (("marginal", "dev_marginal"), ("joint_argmax", "dev_joint_argmax")):
            sc = _dev_score(ablations[aname][dkey])
            if sc > best_r1_sc:
                best_r1_sc = sc
                best_r1_c = (aname, dmode)
    print(f"[Round 1 Best C on DEV]: {best_r1_c} (score={best_r1_sc:.5f})", flush=True)

    win_use_partial = best_r1_c[0] != "C1_head_joint8_full_only"
    win_cw = mild_cw if best_r1_c[0] == "C3_head_joint8_partial_weighted" else None
    win_dmode = best_r1_c[1]

    round2 = {}
    for r2name, ht, up, cw in (
        ("B_lastblk_indep3", "indep3", True, None),
        ("C_lastblk_joint8", "joint8", win_use_partial, win_cw),
    ):
        m_r2, info_r2 = train_candidate(
            r2name, train_x, train_g, train_st, dev_x, dev_g, dev_st, dev_songs, base_thr, device,
            head_type=ht, use_partial=up, class_weights=cw, unfreeze_last_groove_block=True,
            seed=42, epochs=18, lr_head=8e-4, lr_base=1.5e-4, patience=6,
            decode_select_mode=(win_dmode if ht == "joint8" else "marginal"), save_path=None,
        )
        inv_r2 = check_harmony_and_c12_invariance(m_r2, ch_dev_base, dev_x, dev_st, base_thr, win_dmode if ht == "joint8" else "marginal")
        assert inv_r2["harmony_max_logit_diff"] == 0.0
        _, pb_dm, _ = predict_model(m_r2, dev_x, dev_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        ev_dm = evaluate_binary_predictions(pb_dm, g_np[dev_idx], dev_songs)
        e2 = {"train": info_r2, "invariance": inv_r2, "dev_marginal": ev_dm}
        if ht == "joint8":
            _, pb_da, _ = predict_model(m_r2, dev_x, dev_st, base_thr, decode_mode="joint_argmax", is_joint_wrapper=True)
            ev_da = evaluate_binary_predictions(pb_da, g_np[dev_idx], dev_songs)
            e2["dev_joint_argmax"] = ev_da
            print(
                f"[{r2name:20s}] ep={info_r2['best_epoch']:2d} {info_r2['elapsed_s']:5.1f}s | "
                f"DEV-marg: ind={ev_dm['individual']['f1']} gb={ev_dm['pairs']['guitar_bass']['f1']} bk={ev_dm['pairs']['bass_kick']['f1']} | "
                f"DEV-argm: ind={ev_da['individual']['f1']} gb={ev_da['pairs']['guitar_bass']['f1']} bk={ev_da['pairs']['bass_kick']['f1']}",
                flush=True,
            )
        else:
            print(
                f"[{r2name:20s}] ep={info_r2['best_epoch']:2d} {info_r2['elapsed_s']:5.1f}s | "
                f"DEV-marg: ind={ev_dm['individual']['f1']} gb={ev_dm['pairs']['guitar_bass']['f1']} bk={ev_dm['pairs']['bass_kick']['f1']}",
                flush=True,
            )
        round2[r2name] = e2

    # Choose Head-Only vs Last-Block Unfreeze strictly on DEV!
    r2_key = "dev_joint_argmax" if win_dmode == "joint_argmax" else "dev_marginal"
    r2_c_sc = _dev_score(round2["C_lastblk_joint8"][r2_key])
    # Also check the other decode mode of Round 2 C on DEV
    alt_dmode = "marginal" if win_dmode == "joint_argmax" else "joint_argmax"
    alt_key = "dev_joint_argmax" if alt_dmode == "joint_argmax" else "dev_marginal"
    r2_c_alt_sc = _dev_score(round2["C_lastblk_joint8"][alt_key])
    if r2_c_alt_sc > r2_c_sc:
        r2_c_sc = r2_c_alt_sc
        r2_best_dmode = alt_dmode
    else:
        r2_best_dmode = win_dmode

    use_lastblk = r2_c_sc > best_r1_sc + 5e-4
    locked_dmode = r2_best_dmode if use_lastblk else win_dmode
    locked_cfg = {
        "recipe": best_r1_c[0],
        "use_partial": win_use_partial,
        "class_weighted": win_cw is not None,
        "unfreeze_last_groove_block": use_lastblk,
        "decode_mode": locked_dmode,
        "dev_score_r1": round(best_r1_sc, 5),
        "dev_score_r2": round(r2_c_sc, 5),
    }
    print(f"[LOCKED CONFIG FROM DEV]: {locked_cfg}", flush=True)

    # ---- Step 3.4: 3-Seed Matched Verification (42, 101, 202) for BOTH Condition B and Condition C ----
    runs_3seed = {"B_indep3": {}, "C_joint8": {}}
    ep_3s = 18 if use_lastblk else 24
    lr_h_3s = 8e-4 if use_lastblk else 1.5e-3

    for sd in SEEDS:
        # Condition B (matched-budget independent head)
        ck_b = CKPT_DIR / f"B_indep3_s{sd}.pt"
        m_b, info_b = train_candidate(
            f"B_indep3_s{sd}", train_x, train_g, train_st, dev_x, dev_g, dev_st, dev_songs, base_thr, device,
            head_type="indep3", use_partial=True, class_weights=None, unfreeze_last_groove_block=use_lastblk,
            seed=sd, epochs=ep_3s, lr_head=lr_h_3s, lr_base=1.5e-4, patience=6, decode_select_mode="marginal",
            save_path=ck_b,
        )
        inv_b = check_harmony_and_c12_invariance(m_b, ch_hold_base, hold_x, hold_st, base_thr, "marginal")
        assert inv_b["harmony_max_logit_diff"] == 0.0
        _, pb_bd, _ = predict_model(m_b, dev_x, dev_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        _, pb_bh, _ = predict_model(m_b, hold_x, hold_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        ev_bd = evaluate_binary_predictions(pb_bd, g_np[dev_idx], dev_songs)
        ev_bh = evaluate_binary_predictions(pb_bh, g_np[hold_idx], hold_songs)
        runs_3seed["B_indep3"][f"s{sd}"] = {
            "train": info_b, "invariance_hold": inv_b,
            "val_dev": ev_bd, "val_hold": ev_bh,
            "boot_hold_vs_A": paired_song_bootstrap_groove(ev_hold_A["per_song"], ev_bh["per_song"]),
        }

        # Condition C (8-class joint head, locked recipe + decode mode; also log OTHER decode mode for completeness!)
        ck_c = CKPT_DIR / f"C_joint8_s{sd}.pt"
        m_c, info_c = train_candidate(
            f"C_joint8_s{sd}", train_x, train_g, train_st, dev_x, dev_g, dev_st, dev_songs, base_thr, device,
            head_type="joint8", use_partial=win_use_partial, class_weights=win_cw, unfreeze_last_groove_block=use_lastblk,
            seed=sd, epochs=ep_3s, lr_head=lr_h_3s, lr_base=1.5e-4, patience=6, decode_select_mode=locked_dmode,
            save_path=ck_c,
        )
        inv_c = check_harmony_and_c12_invariance(m_c, ch_hold_base, hold_x, hold_st, base_thr, locked_dmode)
        assert inv_c["harmony_max_logit_diff"] == 0.0
        _, pb_cd_m, _ = predict_model(m_c, dev_x, dev_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        _, pb_cd_a, _ = predict_model(m_c, dev_x, dev_st, base_thr, decode_mode="joint_argmax", is_joint_wrapper=True)
        _, pb_ch_m, _ = predict_model(m_c, hold_x, hold_st, base_thr, decode_mode="marginal", is_joint_wrapper=True)
        _, pb_ch_a, _ = predict_model(m_c, hold_x, hold_st, base_thr, decode_mode="joint_argmax", is_joint_wrapper=True)
        ev_cd_m = evaluate_binary_predictions(pb_cd_m, g_np[dev_idx], dev_songs)
        ev_cd_a = evaluate_binary_predictions(pb_cd_a, g_np[dev_idx], dev_songs)
        ev_ch_m = evaluate_binary_predictions(pb_ch_m, g_np[hold_idx], hold_songs)
        ev_ch_a = evaluate_binary_predictions(pb_ch_a, g_np[hold_idx], hold_songs)
        ev_ch_locked = ev_ch_a if locked_dmode == "joint_argmax" else ev_ch_m
        ev_cd_locked = ev_cd_a if locked_dmode == "joint_argmax" else ev_cd_m

        runs_3seed["C_joint8"][f"s{sd}"] = {
            "train": info_c, "invariance_hold": inv_c,
            "val_dev_locked": ev_cd_locked,
            "val_hold_locked": ev_ch_locked,
            "val_dev_marginal": ev_cd_m,
            "val_dev_joint_argmax": ev_cd_a,
            "val_hold_marginal": ev_ch_m,
            "val_hold_joint_argmax": ev_ch_a,
            "boot_hold_vs_A": paired_song_bootstrap_groove(ev_hold_A["per_song"], ev_ch_locked["per_song"]),
            "boot_hold_vs_B": paired_song_bootstrap_groove(ev_bh["per_song"], ev_ch_locked["per_song"]),
        }
        print(
            f"[3-Seed s={sd}] HOLD:\n"
            f"  B (indep3): ind={ev_bh['individual']['f1']} gb={ev_bh['pairs']['guitar_bass']['f1']}(FP={ev_bh['pairs']['guitar_bass']['fp']}) bk={ev_bh['pairs']['bass_kick']['f1']}(FP={ev_bh['pairs']['bass_kick']['fp']}) s8={ev_bh['state8']['macro_f1']} pred={ev_bh['individual']['predicted']}\n"
            f"  C (locked {locked_dmode}): ind={ev_ch_locked['individual']['f1']} gb={ev_ch_locked['pairs']['guitar_bass']['f1']}(FP={ev_ch_locked['pairs']['guitar_bass']['fp']}) bk={ev_ch_locked['pairs']['bass_kick']['f1']}(FP={ev_ch_locked['pairs']['bass_kick']['fp']}) s8={ev_ch_locked['state8']['macro_f1']} pred={ev_ch_locked['individual']['predicted']}\n"
            f"  C (marg)  : ind={ev_ch_m['individual']['f1']} gb={ev_ch_m['pairs']['guitar_bass']['f1']} bk={ev_ch_m['pairs']['bass_kick']['f1']} s8={ev_ch_m['state8']['macro_f1']} | "
            f"C (argm)  : ind={ev_ch_a['individual']['f1']} gb={ev_ch_a['pairs']['guitar_bass']['f1']} bk={ev_ch_a['pairs']['bass_kick']['f1']} s8={ev_ch_a['state8']['macro_f1']}",
            flush=True,
        )

    # ---- Step 4: Promotion Gate Evaluation on VAL_HOLD ----
    def _ms(vals):
        return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]

    def _agg(dlist: list[dict]) -> dict:
        return {
            "indiv_f1": _ms([d["individual"]["f1"] for d in dlist]),
            "indiv_pred_over_ref": _ms([d["individual"]["pred_over_ref"] for d in dlist]),
            "gb_f1": _ms([d["pairs"]["guitar_bass"]["f1"] for d in dlist]),
            "gb_prec": _ms([d["pairs"]["guitar_bass"]["precision"] for d in dlist]),
            "gb_rec": _ms([d["pairs"]["guitar_bass"]["recall"] for d in dlist]),
            "gb_fp": _ms([d["pairs"]["guitar_bass"]["fp"] for d in dlist]),
            "bk_f1": _ms([d["pairs"]["bass_kick"]["f1"] for d in dlist]),
            "bk_prec": _ms([d["pairs"]["bass_kick"]["precision"] for d in dlist]),
            "bk_rec": _ms([d["pairs"]["bass_kick"]["recall"] for d in dlist]),
            "bk_fp": _ms([d["pairs"]["bass_kick"]["fp"] for d in dlist]),
            "all3_f1": _ms([d["pairs"]["all3_111"]["f1"] for d in dlist]),
            "state8_macro_f1": _ms([d["state8"]["macro_f1"] for d in dlist]),
            "roles": {r: _ms([d["roles"][r]["f1"] for d in dlist]) for r in ROLE_NAMES},
        }

    sum_B_hold = _agg([runs_3seed["B_indep3"][f"s{s}"]["val_hold"] for s in SEEDS])
    sum_C_hold = _agg([runs_3seed["C_joint8"][f"s{s}"]["val_hold_locked"] for s in SEEDS])
    sum_C_hold_marg = _agg([runs_3seed["C_joint8"][f"s{s}"]["val_hold_marginal"] for s in SEEDS])
    sum_C_hold_argm = _agg([runs_3seed["C_joint8"][f"s{s}"]["val_hold_joint_argmax"] for s in SEEDS])

    # Check pre-registered promotion criteria per seed on VAL_HOLD!
    seed_gate = {}
    for sd in SEEDS:
        ev_c = runs_3seed["C_joint8"][f"s{sd}"]["val_hold_locked"]
        ev_b = runs_3seed["B_indep3"][f"s{sd}"]["val_hold"]
        inv = runs_3seed["C_joint8"][f"s{sd}"]["invariance_hold"]

        c1_harm = (inv["harmony_max_logit_diff"] == 0.0) and (inv["c12_max_prob_diff"] < 5e-4)
        gb_gain_A = ev_c["pairs"]["guitar_bass"]["f1"] - ev_hold_A["pairs"]["guitar_bass"]["f1"]
        bk_gain_A = ev_c["pairs"]["bass_kick"]["f1"] - ev_hold_A["pairs"]["bass_kick"]["f1"]
        gb_gain_B = ev_c["pairs"]["guitar_bass"]["f1"] - ev_b["pairs"]["guitar_bass"]["f1"]
        bk_gain_B = ev_c["pairs"]["bass_kick"]["f1"] - ev_b["pairs"]["bass_kick"]["f1"]
        c2_joint = (
            (gb_gain_A >= 0.005 or bk_gain_A >= 0.005)
            and (gb_gain_B >= 0.005 or bk_gain_B >= 0.005)
            and (gb_gain_A >= -0.002 and bk_gain_A >= -0.002)
            and (gb_gain_B >= -0.002 and bk_gain_B >= -0.002)
        )
        ind_delta_A = ev_c["individual"]["f1"] - ev_hold_A["individual"]["f1"]
        ind_delta_B = ev_c["individual"]["f1"] - ev_b["individual"]["f1"]
        min_role_delta_A = min(ev_c["roles"][r]["f1"] - ev_hold_A["roles"][r]["f1"] for r in ROLE_NAMES)
        c3_no_reg = (ind_delta_A >= -0.002) and (ind_delta_B >= -0.002) and (min_role_delta_A >= -0.005)
        c4_no_inflation = ev_c["individual"]["predicted"] <= ev_hold_A["individual"]["predicted"] * 1.05
        seed_gate[f"s{sd}"] = {
            "pass_all_val_hold": bool(c1_harm and c2_joint and c3_no_reg and c4_no_inflation),
            "c1_harmony_and_c12": c1_harm,
            "c2_joint_gain_vs_A_and_B": c2_joint,
            "c3_no_indiv_or_role_regression": c3_no_reg,
            "c4_no_attack_inflation": c4_no_inflation,
            "deltas_vs_A": {
                "indiv_f1": round(ind_delta_A, 4), "gb_f1": round(gb_gain_A, 4),
                "bk_f1": round(bk_gain_A, 4), "min_role_f1": round(min_role_delta_A, 4),
            },
            "deltas_vs_B": {
                "indiv_f1": round(ind_delta_B, 4), "gb_f1": round(gb_gain_B, 4), "bk_f1": round(bk_gain_B, 4),
            },
        }

    n_seeds_passed = sum(1 for sd in SEEDS if seed_gate[f"s{sd}"]["pass_all_val_hold"])
    best_dev_seed = max(SEEDS, key=lambda sd: _dev_score(runs_3seed["C_joint8"][f"s{sd}"]["val_dev_locked"]))

    print(f"[VAL_HOLD 3-Seed Gate]: {n_seeds_passed}/3 passed | best_dev_seed=s{best_dev_seed}", flush=True)
    print(f"  Summary B_indep3 HOLD: {json.dumps(sum_B_hold)}", flush=True)
    print(f"  Summary C_joint8 HOLD (locked {locked_dmode}): {json.dumps(sum_C_hold)}", flush=True)
    print(f"  Gate per seed: {json.dumps(seed_gate, indent=2)}", flush=True)

    # Strip huge per_song dicts only? No, keep per_song in separate json or right inside for auditability (only 76 songs = tiny!)
    rep = {
        "bit_order": BGK_BIT_ORDER,
        "base_v2b_checkpoint": str(V2B_CKPT),
        "base_v2b_sha256": sha256_file(V2B_CKPT),
        "base_thresholds": base_thr,
        "test_internal_touched": False,
        "condition_A_frozen_v2b": {"val_dev": ev_dev_A, "val_hold": ev_hold_A},
        "smoke": {"train": sm_info, "invariance": sm_inv},
        "round1_dev_ablations": ablations,
        "round2_dev_lastblk": round2,
        "locked_config_from_dev": locked_cfg,
        "runs_3seed": runs_3seed,
        "summary_3seed_hold": {
            "B_indep3": sum_B_hold,
            "C_joint8_locked": sum_C_hold,
            "C_joint8_marginal": sum_C_hold_marg,
            "C_joint8_joint_argmax": sum_C_hold_argm,
        },
        "promotion_gate_val_hold": {
            "n_seeds_passed": n_seeds_passed,
            "passed_2_of_3_val_hold": n_seeds_passed >= 2,
            "per_seed": seed_gate,
            "best_dev_seed": best_dev_seed,
            "best_dev_checkpoint": runs_3seed["C_joint8"][f"s{best_dev_seed}"]["train"]["checkpoint"],
            "best_dev_checkpoint_sha256": runs_3seed["C_joint8"][f"s{best_dev_seed}"]["train"]["checkpoint_sha256"],
        },
    }
    (OUT_DIR / "stage3_4_training_and_eval_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {OUT_DIR / 'stage3_4_training_and_eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
