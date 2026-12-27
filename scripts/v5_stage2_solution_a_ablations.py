"""Stage 2 (lead_harmony_v5): Solution A — Sparse/Empty Slot Context Ablations & Extended Pilots on RTX 5070.
1. Caches 260-dim strictly melody-only features ONCE (outputs/arrangement_lead_harmony_v5/pop909_v5_features_cache.pt).
2. Runs CUDA smoke tests verifying VRAM, sec/epoch, and metric logging.
3. Runs controlled feature & sparse-loss ablations in CompactSparseContextNet (~100K params, C12-equivariant):
   v4_156 -> v5_asym -> v5_obs_only -> v5_full -> + sparse_loss_weight & contiguous span masking.
4. Runs full EquivariantLeadHarmonyV5Net (Density-Gated C12-Equivariant BiGRU + Self-Attention) pilots & extended runs.
5. Evaluates strictly on VAL_DEV, VAL_HOLD, and full VAL (86 songs); 86 TEST songs are NEVER loaded or touched!
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, transpose_mode_features
from songgen.cover.lead_harmony_v5 import (
    CompactSparseContextNet,
    EquivariantLeadHarmonyV5Net,
    extract_lead_v5_full_features,
    save_v5_checkpoint,
    slice_v5_feature_mode,
    v5_mode_dims,
)
from v4_stage2_experiments import V4_CACHE_PT, eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    OUT,
    calibration_metrics,
    compute_sparse_mask,
    sha256_file,
)

V5_CACHE_PT = OUT / "pop909_v5_features_cache.pt"
CKPT_DIR = OUT / "checkpoints"
EXP_A_JSON = OUT / "experiments_stage2_a.json"
EXP_A_CSV = OUT / "experiments_stage2_a.csv"


def load_or_build_v5_cache() -> dict:
    if V5_CACHE_PT.is_file():
        return torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    full = torch.load(V4_CACHE_PT, map_location="cpu", weights_only=False)
    for sp in ("train", "val", "test"):
        for s in full[sp]:
            s["feats_v5"] = extract_lead_v5_full_features(s["lead"], s["bars"])
            s["sparse_mask"] = compute_sparse_mask(s)
    torch.save(full, V5_CACHE_PT)
    return full


def pad_batch_v5(
    batch_songs: list[dict],
    feature_mode: str,
    device: torch.device,
    *,
    augment_shift: bool = True,
) -> tuple:
    bsz = len(batch_songs)
    max_t = max(s["n_slots"] for s in batch_songs)
    n_pc, n_sc = v5_mode_dims(feature_mode)
    in_dim = 12 * n_pc + n_sc

    x = torch.zeros((bsz, max_t, in_dim), dtype=torch.float32)
    pad_mask = torch.ones((bsz, max_t), dtype=torch.bool)
    sp_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    roots = torch.full((bsz, max_t), -100, dtype=torch.long)
    mm24 = torch.full((bsz, max_t), -100, dtype=torch.long)
    chg = torch.full((bsz, max_t), -1.0, dtype=torch.float32)

    for i, s in enumerate(batch_songs):
        t = s["n_slots"]
        xi = torch.from_numpy(slice_v5_feature_mode(s["feats_v5"], feature_mode).copy())
        ri = torch.from_numpy(s["roots"].copy())
        mi36 = s["majmin"]
        mi24 = np.where(mi36 >= 0, (mi36 // 3) * 2 + (mi36 % 3), -100)
        mi24_t = torch.from_numpy(mi24.astype(np.int64))
        if augment_shift:
            sh = int(np.random.randint(0, 12))
            if sh != 0:
                xi = transpose_mode_features(xi, sh, n_pc)
                ri = torch.where(ri >= 0, (ri + sh) % 12, -100)
                mi24_t = torch.where(mi24_t >= 0, (mi24_t + 2 * sh) % 24, -100)
        x[i, :t] = xi
        pad_mask[i, :t] = False
        sp_mask[i, :t] = torch.from_numpy(s["sparse_mask"])
        roots[i, :t] = ri
        mm24[i, :t] = mi24_t
        chg[i, :t] = torch.from_numpy(s["change_lbl"])

    return x.to(device), pad_mask.to(device), sp_mask.to(device), roots.to(device), mm24.to(device), chg.to(device)


@torch.inference_mode()
def infer_v5(model: torch.nn.Module, songs: list[dict], feature_mode: str, device: torch.device) -> tuple[list[np.ndarray], list[np.ndarray]]:
    model.eval()
    lgs, pcs = [], []
    for s in songs:
        xf = slice_v5_feature_mode(s["feats_v5"], feature_mode)
        x = torch.from_numpy(xf).unsqueeze(0).to(device)
        out = model(x)
        lgs.append(out["chord24_logits"][0].cpu().numpy())
        pcs.append(torch.sigmoid(out["change_logits"][0]).cpu().numpy())
    return lgs, pcs


def apply_contiguous_span_mask(xb: torch.Tensor, pmask: torch.Tensor, feature_mode: str, span_p: float) -> torch.Tensor:
    """Mask contiguous 1-to-3-slot melody spans in local slot PC channels during training to teach gap-bridging."""
    if span_p <= 0.0:
        return xb
    b, t, _ = xb.shape
    mask = torch.zeros((b, t), dtype=torch.bool, device=xb.device)
    starts = (torch.rand((b, t), device=xb.device) < (span_p / 2.0)) & (~pmask)
    mask |= starts
    # Extend ~50% of starts to 2 slots and ~25% to 3 slots
    ext1 = starts & (torch.rand((b, t), device=xb.device) < 0.6)
    mask[:, 1:] |= ext1[:, :-1]
    ext2 = ext1 & (torch.rand((b, t), device=xb.device) < 0.45)
    mask[:, 2:] |= ext2[:, :-2]
    mask &= (~pmask)
    if not mask.any():
        return xb
    xb = xb.clone()
    # Zero ONLY local-slot PC channels [0:36] (strong, long, passing) and [96:108] (step0 anchor);
    # leave multi-bar/global/nearest-obs context intact so model learns to bridge sparse spans from context!
    xb[mask, 0:36] = 0.0
    xb[mask, 96:108] = 0.0
    return xb


def evaluate_full_and_splits(
    songs_all: list[dict],
    lgs_all: list[np.ndarray],
    pcs_all: list[np.ndarray],
    dev_set: set[str],
    hold_set: set[str],
) -> dict:
    lp_all = [lg - np.logaddexp.reduce(lg, axis=-1, keepdims=True) for lg in lgs_all]
    p36_raw = [chord24_to_36(lp.argmax(-1)) for lp in lp_all]
    p36_dirb = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(lp_all, pcs_all)]

    ev_raw = eval_val_detailed(songs_all, p36_raw, pcs_all)
    ev_dirb = eval_val_detailed(songs_all, p36_dirb, pcs_all)
    cal_all = calibration_metrics(songs_all, lgs_all, temperature=1.0)

    dev_idx = [i for i, s in enumerate(songs_all) if s["piece_id"] in dev_set]
    hold_idx = [i for i, s in enumerate(songs_all) if s["piece_id"] in hold_set]
    ev_dev = eval_val_detailed([songs_all[i] for i in dev_idx], [p36_raw[i] for i in dev_idx])
    ev_hold = eval_val_detailed([songs_all[i] for i in hold_idx], [p36_raw[i] for i in hold_idx])
    ev_hold_dirb = eval_val_detailed([songs_all[i] for i in hold_idx], [p36_dirb[i] for i in hold_idx])

    return {
        "raw": ev_raw,
        "dirb": ev_dirb,
        "val_dev_mm_macro": ev_dev["mm_macro"],
        "val_hold_mm_macro": ev_hold["mm_macro"],
        "val_hold_dirb_mm_macro": ev_hold_dirb["mm_macro"],
        "sparse_acc": cal_all["sparse_le2"]["top1"],
        "dense_acc": cal_all["dense_gt2"]["top1"],
        "nll": cal_all["all"]["nll"],
        "brier": cal_all["all"]["brier"],
        "ece": cal_all["all"]["ece"],
        "sparse_ece": cal_all["sparse_le2"]["ece"],
        "dense_ece": cal_all["dense_gt2"]["ece"],
        "top2": cal_all["all"]["top2"],
        "top3": cal_all["all"]["top3"],
    }


def train_v5_run(
    run_name: str,
    arch: str,
    feature_mode: str,
    arch_kwargs: dict,
    train_songs: list[dict],
    val_songs: list[dict],
    dev_set: set[str],
    hold_set: set[str],
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    sparse_loss_w: float = 1.0,
    span_mask_p: float = 0.10,
    change_loss_w: float = 0.30,
    ema_decay: float = 0.985,
    max_songs: int | None = None,
    patience: int = 12,
    save_ckpt: bool = True,
) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_pc, n_sc = v5_mode_dims(feature_mode)
    full_kw = {"n_pc_blocks": n_pc, "n_scalars": n_sc, **arch_kwargs}
    if arch == "compact_sparse":
        model = CompactSparseContextNet(**full_kw).to(device)
    elif arch == "v5_equiv":
        model = EquivariantLeadHarmonyV5Net(**full_kw).to(device)
    else:
        raise ValueError(arch)

    ema_model = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    tr = train_songs[:max_songs] if max_songs is not None else train_songs

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in tr)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in tr)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    t0 = time.perf_counter()
    best_score = -1.0
    best_eval = None
    best_state = deepcopy(model.state_dict())
    best_ep = 0
    best_ema = False
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(tr))
        for i0 in range(0, len(tr), batch_size):
            batch = [tr[int(k)] for k in order[i0 : i0 + batch_size]]
            xb, pmask, spmask, rb, mb, cb = pad_batch_v5(batch, feature_mode, device, augment_shift=True)
            xb = apply_contiguous_span_mask(xb, pmask, feature_mode, span_mask_p)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pmask)
                r_log, c24_log, chg_log = out["root_logits"], out["chord24_logits"], out["change_logits"]

                # Per-slot weighted CE so sparse slots can be balanced cleanly without sacrificing dense slots
                slot_w = torch.where(spmask, torch.full_like(cb, sparse_loss_w), torch.ones_like(cb))
                r_valid = (rb >= 0).float() * slot_w
                m_valid = (mb >= 0).float() * slot_w

                ce_r = F.cross_entropy(r_log.flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(rb)
                ce_m = F.cross_entropy(c24_log.flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(mb)
                loss_root = (ce_r * r_valid).sum() / r_valid.sum().clamp_min(1.0)
                loss_mm = (ce_m * m_valid).sum() / m_valid.sum().clamp_min(1.0)

                c_mask = cb >= 0.0
                loss_chg = F.binary_cross_entropy_with_logits(chg_log[c_mask], cb[c_mask], pos_weight=pos_w) if c_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.55 * loss_root + 1.0 * loss_mm + change_loss_w * loss_chg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                d = min(ema_decay, 1.0 - 1.0 / (ep * 10 + 1))
                for p_e, p_c in zip(ema_model.parameters(), model.parameters()):
                    p_e.mul_(d).add_(p_c, alpha=1.0 - d)
        sched.step()

        # Select checkpoint strictly on VAL_DEV + full VAL (checking EMA from epoch 5)
        lgs_r, pcs_r = infer_v5(model, val_songs, feature_mode, device)
        ev_r = evaluate_full_and_splits(val_songs, lgs_r, pcs_r, dev_set, hold_set)
        cand_ev, cand_st, used_ema = ev_r, model.state_dict(), False
        if ep >= 5 and max_songs is None:
            lgs_e, pcs_e = infer_v5(ema_model, val_songs, feature_mode, device)
            ev_e = evaluate_full_and_splits(val_songs, lgs_e, pcs_e, dev_set, hold_set)
            if ev_e["raw"]["mm_macro"] > ev_r["raw"]["mm_macro"]:
                cand_ev, cand_st, used_ema = ev_e, ema_model.state_dict(), True

        if cand_ev["raw"]["mm_macro"] > best_score + 1e-4:
            best_score = cand_ev["raw"]["mm_macro"]
            best_eval = cand_ev
            best_state = deepcopy(cand_st)
            best_ep = ep
            best_ema = used_ema
            no_imp = 0
        else:
            no_imp += 1
        if max_songs is None and no_imp >= patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram = 0.0
    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()

    ckpt_p = ckpt_sha = None
    if save_ckpt:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_p = CKPT_DIR / f"{run_name}_seed{seed}.pt"
        save_v5_checkpoint(
            ckpt_p, model, arch=arch, feature_mode=feature_mode,
            arch_kwargs=full_kw, rerank_cfg=DIRB_CFG,
            meta={"run_name": run_name, "seed": seed, "used_ema": best_ema, "val": best_eval},
        )
        ckpt_sha = sha256_file(ckpt_p)

    rec = {
        "run_name": run_name, "arch": arch, "feature_mode": feature_mode, "arch_kwargs": full_kw,
        "seed": seed, "params": n_params, "train_songs": len(tr),
        "epochs_run": ep, "best_epoch": best_ep, "used_ema": best_ema,
        "sparse_loss_w": sparse_loss_w, "span_mask_p": span_mask_p,
        "elapsed_s": elapsed, "peak_vram_mb": peak_vram,
        "val_eval": best_eval,
        "checkpoint": str(ckpt_p) if ckpt_p else None, "checkpoint_sha256": ckpt_sha,
    }
    m = best_eval["raw"]
    md = best_eval["dirb"]
    print(
        f"[{run_name:28s} s={seed}] p={n_params:6d} ep={best_ep:2d}/{ep:2d} "
        f"mm={m['mm_macro']:.4f}(+B:{md['mm_macro']:.4f}) dev={best_eval['val_dev_mm_macro']:.4f} hold={best_eval['val_hold_mm_macro']:.4f} "
        f"sp={best_eval['sparse_acc']:.4f} dn={best_eval['dense_acc']:.4f} "
        f"chgF1={m['exact_chg_f1']:.4f}(+B:{md['exact_chg_f1']:.4f}) ECE={best_eval['ece']:.4f} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return model, rec


def flush_logs(records: list[dict]) -> None:
    EXP_A_JSON.write_text(json.dumps({"runs": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with EXP_A_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "run_name", "arch", "feature_mode", "seed", "params", "sp_w", "span_p", "best_ep",
            "val_mm_raw", "val_mm_dirb", "val_dev_mm", "val_hold_mm", "val_root_raw",
            "sparse_acc", "dense_acc", "exact_chgF1_raw", "exact_chgF1_dirb", "FA_dirb", "Miss_dirb",
            "nll", "brier", "ece", "elapsed_s", "peak_vram_mb", "ckpt_sha12",
        ])
        for r in records:
            e = r["val_eval"]
            w.writerow([
                r["run_name"], r["arch"], r["feature_mode"], r["seed"], r["params"], r["sparse_loss_w"], r["span_mask_p"], r["best_epoch"],
                e["raw"]["mm_macro"], e["dirb"]["mm_macro"], e["val_dev_mm_macro"], e["val_hold_mm_macro"], e["raw"]["root_macro"],
                e["sparse_acc"], e["dense_acc"], e["raw"]["exact_chg_f1"], e["dirb"]["exact_chg_f1"],
                e["dirb"]["false_alarms"], e["dirb"]["missed_changes"],
                e["nll"], e["brier"], e["ece"], r["elapsed_s"], r["peak_vram_mb"], (r["checkpoint_sha256"] or "")[:12],
            ])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2 - Solution A] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    full = load_or_build_v5_cache()
    tr_songs, val_songs = full["train"], full["val"]  # TEST NOT TOUCHED!
    inner = json.loads((OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_set = set(inner["val_dev_piece_ids"])
    hold_set = set(inner["val_hold_piece_ids"])
    print(f"Loaded V5 cache: train={len(tr_songs)}, val={len(val_songs)} (dev={len(dev_set)}, hold={len(hold_set)}), feat_dim={tr_songs[0]['feats_v5'].shape[-1]}", flush=True)

    records: list[dict] = []

    # -------------------------------------------------------------------------
    # 0. CUDA SMOKE TESTS (64 songs, 2 epochs)
    # -------------------------------------------------------------------------
    print("\n--- 0. CUDA SMOKE TESTS ---", flush=True)
    _, r_sm1 = train_v5_run(
        "smoke_compact_v5_full", "compact_sparse", "v5_full", {"d_root": 44, "dropout": 0.28},
        tr_songs, val_songs, dev_set, hold_set, device, seed=42, epochs=2, batch_size=16, max_songs=64, save_ckpt=False,
    )
    records.append(r_sm1)
    _, r_sm2 = train_v5_run(
        "smoke_v5_equiv_full", "v5_equiv", "v5_full",
        {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.32},
        tr_songs, val_songs, dev_set, hold_set, device, seed=42, epochs=2, batch_size=12, max_songs=64, save_ckpt=False,
    )
    records.append(r_sm2); flush_logs(records)

    # -------------------------------------------------------------------------
    # 1. COMPACT STANDALONE CONTEXTUAL CLASSIFIER ABLATIONS (Feature & Sparse Loss)
    # -------------------------------------------------------------------------
    print("\n--- 1. COMPACT CLASSIFIER FEATURE & SPARSE-LOSS ABLATIONS (VAL_DEV / VAL_HOLD) ---", flush=True)
    compact_specs = [
        ("C0_compact_v4_156",        "v4_156",      1.00, 0.10),
        ("C1_compact_v5_asym",       "v5_asym",     1.00, 0.10),
        ("C2_compact_v5_obs_only",   "v5_obs_only", 1.00, 0.10),
        ("C3_compact_v5_full",       "v5_full",     1.00, 0.10),
        ("C4_compact_full_spw135",   "v5_full",     1.35, 0.12),
        ("C5_compact_full_spw165",   "v5_full",     1.65, 0.14),
    ]
    compact_recs = []
    for name, fmode, spw, spanp in compact_specs:
        _, r = train_v5_run(
            name, "compact_sparse", fmode, {"d_root": 44, "dropout": 0.28},
            tr_songs, val_songs, dev_set, hold_set, device,
            seed=42, epochs=30, batch_size=18, lr=1.3e-3, weight_decay=2.5e-2,
            sparse_loss_w=spw, span_mask_p=spanp, patience=10,
        )
        records.append(r); compact_recs.append(r); flush_logs(records)

    # Pick winning feature mode & sparse weight from compact ablations (guarding dense_acc >= C0 - 0.005!)
    c0_dense = compact_recs[0]["val_eval"]["dense_acc"]
    feat_cands = compact_recs[:4]
    best_feat_rec = max(feat_cands, key=lambda r: (r["val_eval"]["raw"]["mm_macro"], r["val_eval"]["sparse_acc"]))
    best_fmode = best_feat_rec["feature_mode"]
    spw_cands = [r for r in compact_recs[3:] if r["val_eval"]["dense_acc"] >= c0_dense - 0.006]
    best_spw_rec = max(spw_cands or [compact_recs[3]], key=lambda r: (r["val_eval"]["raw"]["mm_macro"], r["val_eval"]["sparse_acc"]))
    best_spw = best_spw_rec["sparse_loss_w"]
    best_span = best_spw_rec["span_mask_p"]
    print(f"\n--> Compact Ablation Winner: fmode={best_fmode} (mm={best_feat_rec['val_eval']['raw']['mm_macro']}, sp={best_feat_rec['val_eval']['sparse_acc']}) | spw={best_spw} span={best_span}", flush=True)

    # -------------------------------------------------------------------------
    # 2. FULL DENSITY-GATED C12-EQUIVARIANT V5 PILOTS & EXTENDED RUNS
    # -------------------------------------------------------------------------
    print("\n--- 2. FULL V5 DENSITY-GATED C12-EQUIVARIANT PILOTS & EXTENDED RUNS ---", flush=True)
    full_specs = [
        ("V5A_d64_1attn_base",       best_fmode, {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.32}, 1.00, 0.10, 45, 16, 1.2e-3),
        ("V5B_d64_1attn_spw",        best_fmode, {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.32}, max(1.35, best_spw), max(0.12, best_span), 45, 16, 1.2e-3),
        ("V5C_d64_2attn_spw",        best_fmode, {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.34}, max(1.35, best_spw), max(0.12, best_span), 50, 14, 1.1e-3),
        ("V5D_d64_2attn_v5full_bal", "v5_full",  {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.34}, 1.25, 0.12, 50, 14, 1.1e-3),
    ]
    for name, fmode, kw, spw, spanp, eps, bsz, lr in full_specs:
        _, r = train_v5_run(
            name, "v5_equiv", fmode, kw,
            tr_songs, val_songs, dev_set, hold_set, device,
            seed=42, epochs=eps, batch_size=bsz, lr=lr, weight_decay=3.0e-2,
            sparse_loss_w=spw, span_mask_p=spanp, patience=12,
        )
        records.append(r); flush_logs(records)

    print("\n=== STAGE 2 (SOLUTION A) COMPLETE — TOP VAL RUNS ===", flush=True)
    for r in sorted([x for x in records if not x["run_name"].startswith("smoke_")], key=lambda x: x["val_eval"]["dirb"]["mm_macro"], reverse=True)[:6]:
        e = r["val_eval"]
        print(
            f"  {r['run_name']:28s} | mm={e['raw']['mm_macro']:.4f}(+B:{e['dirb']['mm_macro']:.4f}) "
            f"dev={e['val_dev_mm_macro']:.4f} hold={e['val_hold_mm_macro']:.4f} "
            f"sp={e['sparse_acc']:.4f} dn={e['dense_acc']:.4f} chgF1(+B)={e['dirb']['exact_chg_f1']:.4f} ECE={e['ece']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
