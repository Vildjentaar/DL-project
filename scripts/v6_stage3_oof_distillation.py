"""Stage 3 (lead_harmony_v6): Leak-Free OOF V5-Ensemble Knowledge Distillation into a Compact Single Student.

Chosen V6 Direction (justified by Stage 1 & Stage 2):
- Stage 1 proved gold chord is in top-3 on 80.95% (V4) / 81.87% (V5 6-model+Refiner) of VAL slots
  (+29.5 to +31.0 pts ranking headroom), while 91.7% of sparse slots are empty slots (mostly full instrumental bars).
- Stage 2 showed the nested learning curve is still rising at N=698, AND our full workspace audit confirmed
  ZERO additional human-checked chord-labeled compositions exist locally (automated MIDI-inferred chords are NOT mixed).
- Therefore Stage 3 focuses GPU budget on ranking & soft-target distillation:
  1) Build leak-free 3-fold composition-group-disjoint OOF predictions on all 698 train songs from a
     cross-architecture V4 + V5B teacher pair (zero group overlap between fold-train and fold-OOF).
  2) Train a compact single student (EquivariantLeadHarmonyV5Net, d_root=48, 2-BiGRU, 1-Attn, ~155K params —
     40% smaller than V4's 256K and ~10x smaller than the 6-model V5 ensemble) under two matched arms:
       - Gold_Only_Student (alpha_kd=0.0): exact same architecture, features, budget, 3 seeds (42, 101, 202)
       - OOF_Distilled_Student (KD from OOF V4+V5B teacher soft targets + gold labels): exact same architecture,
         features, budget, 3 seeds (42, 101, 202).
  3) KD temperature/alpha selected from at most 2 pilot points strictly on VAL_DEV (leaving VAL_HOLD untouched).
  4) 86 POP909 TEST songs are NEVER loaded or touched!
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
from songgen.cover.lead_harmony_v4 import (
    EquivariantLeadHarmonyNet,
    boundary_guided_rerank,
    mode_dims as v4_mode_dims,
    slice_feature_mode,
    transpose_mode_features,
)
from songgen.cover.lead_harmony_v5 import (
    EquivariantLeadHarmonyV5Net,
    save_v5_checkpoint,
    slice_v5_feature_mode,
    v5_mode_dims,
)
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    EXPECTED_V4_SHA,
    OUT as V5_OUT,
    V4_CKPT,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import (
    V5_CACHE_PT,
    apply_contiguous_span_mask,
    infer_v5,
)
from v5_stage3_solution_b_and_multiseed import (
    SEEDS,
    make_train_group_folds,
    normalize_logp,
    paired_song_bootstrap,
)
from v6_stage1_top3_and_sparse_subtypes import V6_OUT, evaluate_top_k_and_slices

STUDENT_FEATURE_MODE = "v5_full"
STUDENT_ARCH_KWARGS = {
    "d_root": 48,
    "num_gru_layers": 2,
    "num_attn_layers": 1,
    "n_heads": 4,
    "dropout": 0.28,
}
OOF_CACHE_PT = V6_OUT / "oof_v5_cross_teacher_train.pt"
V6_CKPT_DIR = V6_OUT / "checkpoints"


def pad_batch_v4(batch_songs: list[dict], fmode: str, device: torch.device, *, augment_shift: bool = True):
    bsz = len(batch_songs)
    max_t = max(s["n_slots"] for s in batch_songs)
    n_pc, n_sc = v4_mode_dims(fmode)
    in_dim = 12 * n_pc + n_sc
    x = torch.zeros((bsz, max_t, in_dim), dtype=torch.float32)
    pmask = torch.ones((bsz, max_t), dtype=torch.bool)
    roots = torch.full((bsz, max_t), -100, dtype=torch.long)
    mm24 = torch.full((bsz, max_t), -100, dtype=torch.long)
    chg = torch.full((bsz, max_t), -1.0, dtype=torch.float32)
    for i, s in enumerate(batch_songs):
        t = s["n_slots"]
        xi = torch.from_numpy(slice_feature_mode(s["feats_v4"], fmode).copy())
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
        pmask[i, :t] = False
        roots[i, :t] = ri
        mm24[i, :t] = mi24_t
        chg[i, :t] = torch.from_numpy(s["change_lbl"])
    return x.to(device), pmask.to(device), roots.to(device), mm24.to(device), chg.to(device)


def train_v4_fold_teacher(f_tr: list[dict], f_va: list[dict], device: torch.device, seed: int, epochs: int = 24) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Train a fold V4 EquivariantLeadHarmonyNet teacher strictly on f_tr, infer OOF on f_va."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    fmode = "wide_fine"
    n_pc, n_sc = v4_mode_dims(fmode)
    model = EquivariantLeadHarmonyNet(n_pc_blocks=n_pc, n_scalars=n_sc, d_root=64, num_gru_layers=2, num_attn_layers=2, n_heads=4, dropout=0.35).to(device)
    ema_model = deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in f_tr)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in f_tr)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    t0 = time.perf_counter()
    best_sc, best_ep = -1.0, 0
    best_state = deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(f_tr))
        for i0 in range(0, len(f_tr), 16):
            batch = [f_tr[int(k)] for k in order[i0 : i0 + 16]]
            xb, pm, rb, mb, cb = pad_batch_v4(batch, fmode, device, augment_shift=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pm)
                loss_r = F.cross_entropy(out["root_logits"].flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05)
                loss_m = F.cross_entropy(out["chord24_logits"].flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05)
                cm = cb >= 0.0
                loss_c = F.binary_cross_entropy_with_logits(out["change_logits"][cm], cb[cm], pos_weight=pos_w) if cm.any() else torch.tensor(0.0, device=device)
                loss = 0.35 * loss_r + 0.65 * loss_m + 0.30 * loss_c
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(p, alpha=0.015)
        sched.step()
        if ep >= 8:
            l_e, _ = raw_logits_and_pchg(ema_model, f_va, fmode, device)
            ev = eval_val_detailed(f_va, [chord24_to_36(lg.argmax(-1)) for lg in l_e])
            if ev["mm_macro"] > best_sc + 1e-4:
                best_sc, best_ep = ev["mm_macro"], ep
                best_state = deepcopy(ema_model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 7:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        vram = 0.0
    model.load_state_dict(best_state)
    model.eval()
    lgs, pcs = raw_logits_and_pchg(model, f_va, fmode, device)
    return normalize_logp(lgs), pcs, {"best_ep": best_ep, "oof_mm": round(best_sc, 4), "elapsed_s": round(time.perf_counter() - t0, 2), "peak_vram_mb": vram}


def train_v5b_fold_teacher(f_tr: list[dict], f_va: list[dict], device: torch.device, seed: int, epochs: int = 24) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Train a fold V5B EquivariantLeadHarmonyV5Net teacher strictly on f_tr, infer OOF on f_va."""
    from v5_stage2_solution_a_ablations import pad_batch_v5
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    fmode = "v5_full"
    n_pc, n_sc = v5_mode_dims(fmode)
    model = EquivariantLeadHarmonyV5Net(n_pc_blocks=n_pc, n_scalars=n_sc, d_root=64, num_gru_layers=2, num_attn_layers=1, n_heads=4, dropout=0.32).to(device)
    ema_model = deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in f_tr)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in f_tr)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    t0 = time.perf_counter()
    best_sc, best_ep = -1.0, 0
    best_state = deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(f_tr))
        for i0 in range(0, len(f_tr), 16):
            batch = [f_tr[int(k)] for k in order[i0 : i0 + 16]]
            xb, pm, spm, rb, mb, cb = pad_batch_v5(batch, fmode, device, augment_shift=True)
            xb = apply_contiguous_span_mask(xb, pm, fmode, 0.12)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pm)
                sw = torch.where(spm, torch.full_like(cb, 1.35), torch.ones_like(cb))
                rv = (rb >= 0).float() * sw
                mv = (mb >= 0).float() * sw
                ce_r = F.cross_entropy(out["root_logits"].flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(rb)
                ce_m = F.cross_entropy(out["chord24_logits"].flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(mb)
                loss_r = (ce_r * rv).sum() / rv.sum().clamp_min(1.0)
                loss_m = (ce_m * mv).sum() / mv.sum().clamp_min(1.0)
                cm = cb >= 0.0
                loss_c = F.binary_cross_entropy_with_logits(out["change_logits"][cm], cb[cm], pos_weight=pos_w) if cm.any() else torch.tensor(0.0, device=device)
                loss = 0.35 * loss_r + 0.65 * loss_m + 0.30 * loss_c
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(p, alpha=0.015)
        sched.step()
        if ep >= 8:
            l_e, _ = infer_v5(ema_model, f_va, fmode, device)
            ev = eval_val_detailed(f_va, [chord24_to_36(lg.argmax(-1)) for lg in l_e])
            if ev["mm_macro"] > best_sc + 1e-4:
                best_sc, best_ep = ev["mm_macro"], ep
                best_state = deepcopy(ema_model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 7:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        vram = 0.0
    model.load_state_dict(best_state)
    model.eval()
    lgs, pcs = infer_v5(model, f_va, fmode, device)
    return normalize_logp(lgs), pcs, {"best_ep": best_ep, "oof_mm": round(best_sc, 4), "elapsed_s": round(time.perf_counter() - t0, 2), "peak_vram_mb": vram}


def build_or_load_oof_teacher(train_songs: list[dict], device: torch.device) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Generate or load leak-free 3-fold group-disjoint OOF V4+V5B cross-architecture teacher on train (698 songs)."""
    if OOF_CACHE_PT.is_file():
        blob = torch.load(OOF_CACHE_PT, map_location="cpu", weights_only=False)
        print(f"[OOF Teacher] Loaded cached {OOF_CACHE_PT} (oof_mm={blob['meta']['oof_cross_eval']['raw']['mm_macro']:.4f})", flush=True)
        return blob["oof_lp24"], blob["oof_pchg"], blob["meta"]

    t0 = time.perf_counter()
    folds = make_train_group_folds(train_songs, n_folds=3, seed=42)
    oof_lp: list[np.ndarray | None] = [None] * len(train_songs)
    oof_pc: list[np.ndarray | None] = [None] * len(train_songs)
    fold_logs = []

    for fi, val_idx in enumerate(folds):
        vs = set(val_idx)
        f_tr = [train_songs[i] for i in range(len(train_songs)) if i not in vs]
        f_va = [train_songs[i] for i in val_idx]
        # Verify zero composition-group leakage
        assert len({s["group_id"] for s in f_tr} & {s["group_id"] for s in f_va}) == 0

        lp_v4, pc_v4, info_v4 = train_v4_fold_teacher(f_tr, f_va, device, seed=42 + fi, epochs=24)
        lp_v5, pc_v5, info_v5 = train_v5b_fold_teacher(f_tr, f_va, device, seed=142 + fi, epochs=24)

        lp_ens = normalize_logp([0.5 * a + 0.5 * b for a, b in zip(lp_v4, lp_v5)])
        pc_ens = [0.5 * a + 0.5 * b for a, b in zip(pc_v4, pc_v5)]
        ev_ens = eval_val_detailed(f_va, [chord24_to_36(lp.argmax(-1)) for lp in lp_ens])

        for idx_s, lp, pc in zip(val_idx, lp_ens, pc_ens):
            oof_lp[idx_s] = lp.astype(np.float32)
            oof_pc[idx_s] = pc.astype(np.float32)

        flog = {
            "fold": fi, "n_train": len(f_tr), "n_oof": len(f_va),
            "v4_fold": info_v4, "v5b_fold": info_v5,
            "cross_oof_mm_macro": ev_ens["mm_macro"],
        }
        fold_logs.append(flog)
        print(
            f"[OOF Fold {fi}] v4={info_v4['oof_mm']:.4f} ({info_v4['elapsed_s']}s) | "
            f"v5b={info_v5['oof_mm']:.4f} ({info_v5['elapsed_s']}s) | "
            f"cross_ens={ev_ens['mm_macro']:.4f}",
            flush=True,
        )

    oof_lp_f = [x for x in oof_lp if x is not None]
    oof_pc_f = [x for x in oof_pc if x is not None]
    assert len(oof_lp_f) == len(train_songs)

    oof_eval = evaluate_top_k_and_slices(train_songs, oof_lp_f, oof_pc_f)
    meta = {
        "n_folds": 3, "fold_seed": 42, "group_disjoint_verified": True,
        "folds": fold_logs,
        "oof_cross_eval": {
            "raw": oof_eval["raw"],
            "dirb": oof_eval["dirb"],
            "calibration": oof_eval["calibration"],
            "top3_micro": oof_eval["slices"]["all"]["top3_micro"],
            "sparse_top1": oof_eval["slices"]["sparse"]["top1_micro"],
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    torch.save({"oof_lp24": oof_lp_f, "oof_pchg": oof_pc_f, "meta": meta}, OOF_CACHE_PT)
    print(
        f"[OOF Teacher DONE] 698-song OOF mm_macro={oof_eval['raw']['mm_macro']:.4f} "
        f"(+B {oof_eval['dirb']['mm_macro']:.4f}) top3={oof_eval['slices']['all']['top3_micro']:.4f} "
        f"NLL={oof_eval['calibration']['nll']:.4f} ECE={oof_eval['calibration']['ece']:.4f} in {meta['total_elapsed_s']}s",
        flush=True,
    )
    return oof_lp_f, oof_pc_f, meta


def pad_batch_student(
    batch_indices: list[int],
    train_songs: list[dict],
    oof_lp24: list[np.ndarray] | None,
    oof_pchg: list[np.ndarray] | None,
    feature_mode: str,
    device: torch.device,
    *,
    augment_shift: bool = True,
):
    bsz = len(batch_indices)
    max_t = max(train_songs[k]["n_slots"] for k in batch_indices)
    n_pc, n_sc = v5_mode_dims(feature_mode)
    in_dim = 12 * n_pc + n_sc

    x = torch.zeros((bsz, max_t, in_dim), dtype=torch.float32)
    pmask = torch.ones((bsz, max_t), dtype=torch.bool)
    spmask = torch.zeros((bsz, max_t), dtype=torch.bool)
    roots = torch.full((bsz, max_t), -100, dtype=torch.long)
    mm24 = torch.full((bsz, max_t), -100, dtype=torch.long)
    chg = torch.full((bsz, max_t), -1.0, dtype=torch.float32)
    t_lp24 = torch.zeros((bsz, max_t, 24), dtype=torch.float32)
    t_pchg = torch.zeros((bsz, max_t), dtype=torch.float32)

    for i, k in enumerate(batch_indices):
        s = train_songs[k]
        t = s["n_slots"]
        xi = torch.from_numpy(slice_v5_feature_mode(s["feats_v5"], feature_mode).copy())
        ri = torch.from_numpy(s["roots"].copy())
        mi36 = s["majmin"]
        mi24 = np.where(mi36 >= 0, (mi36 // 3) * 2 + (mi36 % 3), -100)
        mi24_t = torch.from_numpy(mi24.astype(np.int64))
        lpk = torch.from_numpy(oof_lp24[k].copy()) if oof_lp24 is not None else None

        if augment_shift:
            sh = int(np.random.randint(0, 12))
            if sh != 0:
                xi = transpose_mode_features(xi, sh, n_pc)
                ri = torch.where(ri >= 0, (ri + sh) % 12, -100)
                mi24_t = torch.where(mi24_t >= 0, (mi24_t + 2 * sh) % 24, -100)
                if lpk is not None:
                    # Exact C12 transposition equivariance on 24 chord classes (12 roots x 2 maj/min)!
                    lpk = lpk.roll(2 * sh, dims=-1)

        x[i, :t] = xi
        pmask[i, :t] = False
        spmask[i, :t] = torch.from_numpy(s["sparse_mask"])
        roots[i, :t] = ri
        mm24[i, :t] = mi24_t
        chg[i, :t] = torch.from_numpy(s["change_lbl"])
        if lpk is not None:
            t_lp24[i, :t] = lpk
        if oof_pchg is not None:
            t_pchg[i, :t] = torch.from_numpy(oof_pchg[k].copy())

    return (
        x.to(device), pmask.to(device), spmask.to(device),
        roots.to(device), mm24.to(device), chg.to(device),
        t_lp24.to(device), t_pchg.to(device),
    )


def train_student_run(
    run_name: str,
    train_songs: list[dict],
    val_songs: list[dict],
    dev_set: set[str],
    hold_set: set[str],
    oof_lp24: list[np.ndarray] | None,
    oof_pchg: list[np.ndarray] | None,
    device: torch.device,
    *,
    seed: int,
    alpha_kd: float = 0.0,
    kd_temp: float = 1.5,
    chg_kd_w: float = 0.0,
    epochs: int = 42,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    sparse_loss_w: float = 1.35,
    span_mask_p: float = 0.12,
    change_loss_w: float = 0.30,
    ema_decay: float = 0.985,
    patience: int = 12,
    save_ckpt: bool = True,
) -> tuple[torch.nn.Module, dict, list[np.ndarray], list[np.ndarray]]:
    """Train compact student model either Gold-Only (alpha_kd=0) or OOF-Distilled (alpha_kd>0)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_pc, n_sc = v5_mode_dims(STUDENT_FEATURE_MODE)
    full_kw = {"n_pc_blocks": n_pc, "n_scalars": n_sc, **STUDENT_ARCH_KWARGS}
    model = EquivariantLeadHarmonyV5Net(**full_kw).to(device)
    ema_model = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in train_songs)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in train_songs)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    dev_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in dev_set]
    hold_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in hold_set]
    val_dev_songs = [val_songs[i] for i in dev_idx]
    val_hold_songs = [val_songs[i] for i in hold_idx]

    t0 = time.perf_counter()
    best_sc = -1.0
    best_ep = 0
    best_ema = False
    best_state = deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train_songs))
        for i0 in range(0, len(train_songs), batch_size):
            b_idx = [int(k) for k in order[i0 : i0 + batch_size]]
            xb, pm, spm, rb, mb, cb, tlp, tpc = pad_batch_student(
                b_idx, train_songs, oof_lp24, oof_pchg, STUDENT_FEATURE_MODE, device, augment_shift=True
            )
            xb = apply_contiguous_span_mask(xb, pm, STUDENT_FEATURE_MODE, span_mask_p)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pm)
                r_log, c24_log, chg_log = out["root_logits"], out["chord24_logits"], out["change_logits"]

                sw = torch.where(spm, torch.full_like(cb, sparse_loss_w), torch.ones_like(cb))
                rv = (rb >= 0).float() * sw
                mv = (mb >= 0).float() * sw

                ce_r = F.cross_entropy(r_log.flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(rb)
                ce_m = F.cross_entropy(c24_log.flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(mb)
                loss_root = (ce_r * rv).sum() / rv.sum().clamp_min(1.0)
                loss_mm = (ce_m * mv).sum() / mv.sum().clamp_min(1.0)
                loss_gold = 0.35 * loss_root + 0.65 * loss_mm

                if alpha_kd > 0.0 and oof_lp24 is not None:
                    # Soft OOF teacher KL distillation across ALL non-padded slots (even unlabelled slots carry soft melody->chord signal!)
                    # Weight valid slots + sparse slots cleanly
                    kd_w = (~pm).float() * sw
                    p_teach_T = F.softmax(tlp / kd_temp, dim=-1)
                    logp_stud_T = F.log_softmax(c24_log / kd_temp, dim=-1)
                    kl_slot = F.kl_div(logp_stud_T, p_teach_T, reduction="none").sum(dim=-1) * (kd_temp * kd_temp)
                    loss_kd_c24 = (kl_slot * kd_w).sum() / kd_w.sum().clamp_min(1.0)
                    # Also distill 12-class root marginal so root ranking aligns with teacher
                    p_teach_r = p_teach_T.view(p_teach_T.shape[0], p_teach_T.shape[1], 12, 2).sum(dim=-1)
                    logp_stud_r = F.log_softmax(r_log / kd_temp, dim=-1)
                    kl_r = F.kl_div(logp_stud_r, p_teach_r, reduction="none").sum(dim=-1) * (kd_temp * kd_temp)
                    loss_kd_r = (kl_r * kd_w).sum() / kd_w.sum().clamp_min(1.0)
                    loss_kd = 0.25 * loss_kd_r + 0.75 * loss_kd_c24
                    loss_harm = (1.0 - alpha_kd) * loss_gold + alpha_kd * loss_kd
                else:
                    loss_harm = loss_gold

                cm = cb >= 0.0
                if cm.any():
                    loss_chg_gold = F.binary_cross_entropy_with_logits(chg_log[cm], cb[cm], pos_weight=pos_w)
                    if chg_kd_w > 0.0 and oof_pchg is not None:
                        loss_chg_soft = F.binary_cross_entropy_with_logits(chg_log[cm], tpc[cm].clamp(1e-4, 1.0 - 1e-4))
                        loss_chg = (1.0 - chg_kd_w) * loss_chg_gold + chg_kd_w * loss_chg_soft
                    else:
                        loss_chg = loss_chg_gold
                else:
                    loss_chg = torch.tensor(0.0, device=device)

                loss = loss_harm + change_loss_w * loss_chg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
        sched.step()

        # Select best epoch strictly on VAL_DEV (leaving VAL_HOLD untouched for unbiased inner check!)
        if ep >= 8:
            l_r, _ = infer_v5(model, val_dev_songs, STUDENT_FEATURE_MODE, device)
            l_e, _ = infer_v5(ema_model, val_dev_songs, STUDENT_FEATURE_MODE, device)
            ev_r = eval_val_detailed(val_dev_songs, [chord24_to_36(lg.argmax(-1)) for lg in l_r])
            ev_e = eval_val_detailed(val_dev_songs, [chord24_to_36(lg.argmax(-1)) for lg in l_e])
            use_e = ev_e["mm_macro"] >= ev_r["mm_macro"]
            sc = ev_e["mm_macro"] if use_e else ev_r["mm_macro"]
            if sc > best_sc + 1e-4:
                best_sc = sc
                best_ep = ep
                best_ema = use_e
                best_state = deepcopy((ema_model if use_e else model).state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram = 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    model.load_state_dict(best_state)
    model.eval()
    l_val, p_val = infer_v5(model, val_songs, STUDENT_FEATURE_MODE, device)
    lp_val = normalize_logp(l_val)
    ev_all = evaluate_top_k_and_slices(val_songs, lp_val, p_val)
    ev_dev = evaluate_top_k_and_slices(val_dev_songs, [lp_val[i] for i in dev_idx], [p_val[i] for i in dev_idx])
    ev_hold = evaluate_top_k_and_slices(val_hold_songs, [lp_val[i] for i in hold_idx], [p_val[i] for i in hold_idx])

    ckpt_path = None
    ckpt_sha = None
    if save_ckpt:
        V6_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = V6_CKPT_DIR / f"{run_name}.pt"
        save_v5_checkpoint(
            ckpt_path, model, arch="v5_equiv", feature_mode=STUDENT_FEATURE_MODE,
            arch_kwargs=full_kw, rerank_cfg=DIRB_CFG, temperature=1.0,
            meta={"run_name": run_name, "seed": seed, "alpha_kd": alpha_kd, "kd_temp": kd_temp, "chg_kd_w": chg_kd_w, "best_epoch": best_ep},
        )
        ckpt_sha = sha256_file(ckpt_path)

    rec = {
        "run_name": run_name, "seed": seed, "params": n_params,
        "alpha_kd": alpha_kd, "kd_temp": kd_temp, "chg_kd_w": chg_kd_w,
        "epochs": epochs, "best_epoch": best_ep, "best_ema": best_ema,
        "elapsed_s": elapsed, "peak_vram_mb": peak_vram,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "ckpt_sha256": ckpt_sha,
        "val_dev_mm_raw": ev_dev["raw"]["mm_macro"],
        "val_dev_mm_dirb": ev_dev["dirb"]["mm_macro"],
        "val_hold_mm_raw": ev_hold["raw"]["mm_macro"],
        "val_hold_mm_dirb": ev_hold["dirb"]["mm_macro"],
        "val_eval": ev_all,
    }
    s_all = ev_all["slices"]["all"]
    s_sp = ev_all["slices"]["sparse"]
    print(
        f"[{run_name:30s}] sd={seed:3d} a={alpha_kd:.2f} T={kd_temp:.1f} | ep={best_ep:2d} | "
        f"VAL mm={ev_all['raw']['mm_macro']:.4f}(+B {ev_all['dirb']['mm_macro']:.4f}) "
        f"[dev={ev_dev['dirb']['mm_macro']:.4f}, hold={ev_hold['dirb']['mm_macro']:.4f}] | "
        f"t3={s_all['top3_micro']:.4f} sp={s_sp['top1_micro']:.4f} "
        f"chgF1={ev_all['dirb']['exact_chg_f1']:.4f} FA/M={ev_all['dirb']['false_alarms']}/{ev_all['dirb']['missed_changes']} "
        f"NLL={ev_all['calibration']['nll']:.4f} ECE={ev_all['calibration']['ece']:.4f} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return model, rec, lp_val, p_val


def agg_3seed(recs: list[dict]) -> dict:
    def _ms(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "values": [round(float(v), 4) for v in vals]}
    return {
        "n_seeds": len(recs),
        "seeds": [r["seed"] for r in recs],
        "params": recs[0]["params"],
        "mm_macro_raw": _ms([r["val_eval"]["raw"]["mm_macro"] for r in recs]),
        "mm_macro_dirb": _ms([r["val_eval"]["dirb"]["mm_macro"] for r in recs]),
        "mm_micro_dirb": _ms([r["val_eval"]["dirb"]["mm_micro"] for r in recs]),
        "root_macro_dirb": _ms([r["val_eval"]["dirb"]["root_macro"] for r in recs]),
        "val_dev_mm_dirb": _ms([r["val_dev_mm_dirb"] for r in recs]),
        "val_hold_mm_dirb": _ms([r["val_hold_mm_dirb"] for r in recs]),
        "top2_micro": _ms([r["val_eval"]["slices"]["all"]["top2_micro"] for r in recs]),
        "top3_micro": _ms([r["val_eval"]["slices"]["all"]["top3_micro"] for r in recs]),
        "sparse_top1": _ms([r["val_eval"]["slices"]["sparse"]["top1_micro"] for r in recs]),
        "sparse_empty_top1": _ms([r["val_eval"]["slices"]["sparse_empty_slot"]["top1_micro"] for r in recs]),
        "sparse_carry_top1": _ms([r["val_eval"]["slices"]["sparse_carryover_only"]["top1_micro"] for r in recs]),
        "sparse_few_top1": _ms([r["val_eval"]["slices"]["sparse_few_new_attacks"]["top1_micro"] for r in recs]),
        "dense_top1": _ms([r["val_eval"]["slices"]["dense"]["top1_micro"] for r in recs]),
        "exact_chg_f1": _ms([r["val_eval"]["dirb"]["exact_chg_f1"] for r in recs]),
        "tol1_chg_f1": _ms([r["val_eval"]["dirb"]["tol1_chg_f1"] for r in recs]),
        "false_alarms": _ms([r["val_eval"]["dirb"]["false_alarms"] for r in recs]),
        "missed_changes": _ms([r["val_eval"]["dirb"]["missed_changes"] for r in recs]),
        "nll": _ms([r["val_eval"]["calibration"]["nll"] for r in recs]),
        "brier": _ms([r["val_eval"]["calibration"]["brier"] for r in recs]),
        "ece": _ms([r["val_eval"]["calibration"]["ece"] for r in recs]),
    }


def main() -> int:
    t0 = time.perf_counter()
    V6_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6 Stage 3] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    # Verify V4 untouched
    assert sha256_file(V4_CKPT) == EXPECTED_V4_SHA

    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs = cache["train"]
    val_songs = cache["val"]
    del cache  # 86 TEST songs NEVER loaded!

    inner = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_set = set(inner["val_dev_piece_ids"])
    hold_set = set(inner["val_hold_piece_ids"])

    # 1. Leak-free 3-fold OOF V4+V5B teacher on train (698 songs)
    oof_lp, oof_pc, oof_meta = build_or_load_oof_teacher(train_songs, device)

    # 2. Load V4 locked control predictions on VAL for paired bootstrap
    from songgen.cover.lead_harmony_v4 import load_v4_checkpoint
    m_v4, b_v4 = load_v4_checkpoint(V4_CKPT)
    m_v4 = m_v4.to(device)
    v4_lg, v4_pc = raw_logits_and_pchg(m_v4, val_songs, b_v4["feature_mode"], device)
    v4_lp = normalize_logp(v4_lg)
    v4_p36 = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(v4_lp, v4_pc)]

    # 3. Quick 2-point KD hyperparameter check on seed=42 (selecting strictly on VAL_DEV!)
    print("\n--- Step 3A: Gold-Only vs 2 KD settings (seed=42, selected strictly on VAL_DEV) ---", flush=True)
    gold_recs, gold_lps, gold_pcs = [], [], []
    _, rec_g42, lp_g42, pc_g42 = train_student_run(
        "V6_gold_student_s42", train_songs, val_songs, dev_set, hold_set, None, None, device,
        seed=42, alpha_kd=0.0, kd_temp=1.5, chg_kd_w=0.0, save_ckpt=True,
    )
    gold_recs.append(rec_g42); gold_lps.append(lp_g42); gold_pcs.append(pc_g42)

    kd_pilots = []
    for cfg_name, alpha, temp, ckw in [
        ("kd_a045_T15", 0.45, 1.5, 0.30),
        ("kd_a065_T20", 0.65, 2.0, 0.35),
    ]:
        _, rec_p, lp_p, pc_p = train_student_run(
            f"V6_pilot_{cfg_name}_s42", train_songs, val_songs, dev_set, hold_set, oof_lp, oof_pc, device,
            seed=42, alpha_kd=alpha, kd_temp=temp, chg_kd_w=ckw, save_ckpt=True,
        )
        kd_pilots.append((cfg_name, alpha, temp, ckw, rec_p, lp_p, pc_p))

    # Pick winning KD config strictly by VAL_DEV mm_macro (+B) (with NLL tie-break)
    kd_pilots.sort(key=lambda x: (x[4]["val_dev_mm_dirb"], -x[4]["val_eval"]["calibration"]["nll"]), reverse=True)
    best_cfg_name, best_alpha, best_temp, best_ckw, rec_k42, lp_k42, pc_k42 = kd_pilots[0]
    print(f"\n[Selected KD Config on VAL_DEV]: {best_cfg_name} (alpha={best_alpha}, T={best_temp}, chg_kd_w={best_ckw})", flush=True)

    # 4. Complete 3-seed (42, 101, 202) matched comparison: Gold-Only Student vs OOF-Distilled Student
    print("\n--- Step 3B: Full 3-Seed Repeatability (42, 101, 202) — Gold-Only vs OOF-Distilled ---", flush=True)
    kd_recs, kd_lps, kd_pcs = [rec_k42], [lp_k42], [pc_k42]
    for sd in (101, 202):
        _, rg, lpg, pcg = train_student_run(
            f"V6_gold_student_s{sd}", train_songs, val_songs, dev_set, hold_set, None, None, device,
            seed=sd, alpha_kd=0.0, kd_temp=1.5, chg_kd_w=0.0, save_ckpt=True,
        )
        gold_recs.append(rg); gold_lps.append(lpg); gold_pcs.append(pcg)

        _, rk, lpk, pck = train_student_run(
            f"V6_oof_kd_student_s{sd}", train_songs, val_songs, dev_set, hold_set, oof_lp, oof_pc, device,
            seed=sd, alpha_kd=best_alpha, kd_temp=best_temp, chg_kd_w=best_ckw, save_ckpt=True,
        )
        kd_recs.append(rk); kd_lps.append(lpk); kd_pcs.append(pck)

    agg_gold = agg_3seed(gold_recs)
    agg_kd = agg_3seed(kd_recs)

    # Pick single best seed strictly on VAL_DEV for both arms, plus 3-seed ensemble of distilled student
    best_gold_i = int(np.argmax([r["val_dev_mm_dirb"] for r in gold_recs]))
    best_kd_i = int(np.argmax([r["val_dev_mm_dirb"] for r in kd_recs]))

    p36_gold_best = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(gold_lps[best_gold_i], gold_pcs[best_gold_i])]
    p36_kd_best = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd_lps[best_kd_i], kd_pcs[best_kd_i])]

    # Paired bootstrap: OOF-Distilled Student vs Gold-Only Student (seed-matched pairs + best single) AND vs V4 control
    boot_kd_vs_gold_per_seed = {}
    for idx_s, sd in enumerate(SEEDS):
        pg = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(gold_lps[idx_s], gold_pcs[idx_s])]
        pk = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd_lps[idx_s], kd_pcs[idx_s])]
        boot_kd_vs_gold_per_seed[str(sd)] = paired_song_bootstrap(val_songs, pg, pk, n_boot=1000, seed=42)

    boot_kd_best_vs_v4 = paired_song_bootstrap(val_songs, v4_p36, p36_kd_best, n_boot=1000, seed=42)
    boot_kd_best_vs_gold_best = paired_song_bootstrap(val_songs, p36_gold_best, p36_kd_best, n_boot=1000, seed=42)

    # Also check 3-seed ensemble of OOF-Distilled Students vs 3-seed Gold Students (compact 3x155K=465K)
    gold_ens_lp = normalize_logp([np.mean([m[i] for m in gold_lps], axis=0) for i in range(len(val_songs))])
    gold_ens_pc = [np.mean([p[i] for p in gold_pcs], axis=0) for i in range(len(val_songs))]
    kd_ens_lp = normalize_logp([np.mean([m[i] for m in kd_lps], axis=0) for i in range(len(val_songs))])
    kd_ens_pc = [np.mean([p[i] for p in kd_pcs], axis=0) for i in range(len(val_songs))]
    ev_gold_ens = evaluate_top_k_and_slices(val_songs, gold_ens_lp, gold_ens_pc)
    ev_kd_ens = evaluate_top_k_and_slices(val_songs, kd_ens_lp, kd_ens_pc)
    p36_kd_ens = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd_ens_lp, kd_ens_pc)]
    boot_kd_ens_vs_v4 = paired_song_bootstrap(val_songs, v4_p36, p36_kd_ens, n_boot=1000, seed=42)

    print("\n=== STAGE 3 SUMMARY (VAL, 86 songs, 12,688 equal slots) ===", flush=True)
    print(
        f"Gold-Only Student (3-seed mean, {agg_gold['params']:,}p): "
        f"mm(+B)={agg_gold['mm_macro_dirb']['mean']:.4f}±{agg_gold['mm_macro_dirb']['std']:.4f} | "
        f"sp={agg_gold['sparse_top1']['mean']:.4f} | t3={agg_gold['top3_micro']['mean']:.4f} | "
        f"chgF1={agg_gold['exact_chg_f1']['mean']:.4f} | FA/M={agg_gold['false_alarms']['mean']:.0f}/{agg_gold['missed_changes']['mean']:.0f} | "
        f"NLL={agg_gold['nll']['mean']:.4f} ECE={agg_gold['ece']['mean']:.4f}"
    )
    print(
        f"OOF-Distilled Student (3-seed mean, {agg_kd['params']:,}p): "
        f"mm(+B)={agg_kd['mm_macro_dirb']['mean']:.4f}±{agg_kd['mm_macro_dirb']['std']:.4f} | "
        f"sp={agg_kd['sparse_top1']['mean']:.4f} | t3={agg_kd['top3_micro']['mean']:.4f} | "
        f"chgF1={agg_kd['exact_chg_f1']['mean']:.4f} | FA/M={agg_kd['false_alarms']['mean']:.0f}/{agg_kd['missed_changes']['mean']:.0f} | "
        f"NLL={agg_kd['nll']['mean']:.4f} ECE={agg_kd['ece']['mean']:.4f}"
    )
    print(
        f"OOF-Distilled Best Single (s={kd_recs[best_kd_i]['seed']}) vs V4: "
        f"Δmm={boot_kd_best_vs_v4['delta_mm_macro']['mean']:+.4f} CI[{boot_kd_best_vs_v4['delta_mm_macro']['ci95_lo']:+.4f},{boot_kd_best_vs_v4['delta_mm_macro']['ci95_hi']:+.4f}] "
        f"W/L/T={boot_kd_best_vs_v4['win_loss_tie']}"
    )
    print(
        f"OOF-Distilled 3-seed Ens ({3*agg_kd['params']:,}p): "
        f"mm(+B)={ev_kd_ens['dirb']['mm_macro']:.4f} | sp={ev_kd_ens['slices']['sparse']['top1_micro']:.4f} | "
        f"t3={ev_kd_ens['slices']['all']['top3_micro']:.4f} | chgF1={ev_kd_ens['dirb']['exact_chg_f1']:.4f} | "
        f"NLL={ev_kd_ens['calibration']['nll']:.4f} ECE={ev_kd_ens['calibration']['ece']:.4f}"
    )

    report = {
        "stage": "V6_stage3_oof_distillation",
        "test_untouched": True,
        "student_arch": {"arch": "EquivariantLeadHarmonyV5Net", "feature_mode": STUDENT_FEATURE_MODE, "arch_kwargs": STUDENT_ARCH_KWARGS, "params": agg_kd["params"]},
        "oof_teacher_meta": oof_meta,
        "kd_pilot_selection_on_val_dev": {
            "selected_cfg": best_cfg_name,
            "alpha_kd": best_alpha, "kd_temp": best_temp, "chg_kd_w": best_ckw,
            "pilots": [
                {
                    "cfg_name": nm, "alpha_kd": a, "kd_temp": t, "chg_kd_w": c,
                    "val_dev_mm_dirb": r["val_dev_mm_dirb"], "val_hold_mm_dirb": r["val_hold_mm_dirb"],
                    "val_all_mm_dirb": r["val_eval"]["dirb"]["mm_macro"], "nll": r["val_eval"]["calibration"]["nll"],
                }
                for nm, a, t, c, r, _, _ in kd_pilots
            ],
        },
        "gold_only_3seed_runs": gold_recs,
        "oof_distilled_3seed_runs": kd_recs,
        "gold_only_3seed_agg": agg_gold,
        "oof_distilled_3seed_agg": agg_kd,
        "gold_only_3seed_ensemble_val": ev_gold_ens,
        "oof_distilled_3seed_ensemble_val": ev_kd_ens,
        "best_single_selected_on_val_dev": {
            "gold_best_seed": gold_recs[best_gold_i]["seed"],
            "kd_best_seed": kd_recs[best_kd_i]["seed"],
            "kd_best_ckpt": kd_recs[best_kd_i]["ckpt_path"],
            "kd_best_sha256": kd_recs[best_kd_i]["ckpt_sha256"],
        },
        "bootstrap_vs_controls": {
            "kd_vs_gold_per_seed": boot_kd_vs_gold_per_seed,
            "kd_best_vs_gold_best": boot_kd_best_vs_gold_best,
            "kd_best_vs_v4_locked": boot_kd_best_vs_v4,
            "kd_3seed_ens_vs_v4_locked": boot_kd_ens_vs_v4,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = V6_OUT / "stage3_oof_distillation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Update STATUS.md
    status_path = V6_OUT / "STATUS.md"
    prev = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    append_md = f"""
## Aşama 3 Özeti — V5 Ensemble OOF Bilgi Damıtma (Kompakt Öğrenci `{agg_kd['params']:,}` param, 3 Seed `42/101/202`, `VAL`)
- **OOF Öğretmen (`698` train, 3-fold grup-ayrık `V4+V5B` çapraz ensemble):** OOF `mm_macro = {oof_meta['oof_cross_eval']['raw']['mm_macro']:.4f}`, `top-3 = {oof_meta['oof_cross_eval']['top3_micro']:.4f}`, `NLL = {oof_meta['oof_cross_eval']['calibration']['nll']:.4f}`.
- **Seçilen KD ayarı (`VAL_DEV`):** `{best_cfg_name}` (`alpha_kd={best_alpha}`, `T={best_temp}`, `chg_kd_w={best_ckw}`).
- **Yalnızca Gerçek Etiket (`Gold-Only` 3-seed ort.):** `mm(+B) = {agg_gold['mm_macro_dirb']['mean']:.4f} ± {agg_gold['mm_macro_dirb']['std']:.4f}`, `sparse = {agg_gold['sparse_top1']['mean']:.4f}`, `top-3 = {agg_gold['top3_micro']['mean']:.4f}`, `chgF1 = {agg_gold['exact_chg_f1']['mean']:.4f}`, `FA/Miss = {agg_gold['false_alarms']['mean']:.0f}/{agg_gold['missed_changes']['mean']:.0f}`, `NLL = {agg_gold['nll']['mean']:.4f}`, `ECE = {agg_gold['ece']['mean']:.4f}`.
- **OOF Damıtılmış Öğrenci (`OOF-KD` 3-seed ort.):** `mm(+B) = {agg_kd['mm_macro_dirb']['mean']:.4f} ± {agg_kd['mm_macro_dirb']['std']:.4f}`, `sparse = {agg_kd['sparse_top1']['mean']:.4f}`, `top-3 = {agg_kd['top3_micro']['mean']:.4f}`, `chgF1 = {agg_kd['exact_chg_f1']['mean']:.4f}`, `FA/Miss = {agg_kd['false_alarms']['mean']:.0f}/{agg_kd['missed_changes']['mean']:.0f}`, `NLL = {agg_kd['nll']['mean']:.4f}`, `ECE = {agg_kd['ece']['mean']:.4f}`.
- **Toplam Aşama 3 süresi:** `{report['total_elapsed_s']}s`.
"""
    status_path.write_text(prev + append_md, encoding="utf-8")
    print(f"[V6 Stage 3] Saved {out_path} in {report['total_elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
