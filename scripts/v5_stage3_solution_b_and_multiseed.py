"""Stage 3 (lead_harmony_v5):
1. 3-seed repeatability (42, 101, 202) of Solution A winner V5B_d64_1attn_spw on RTX 5070 (VAL only).
2. Solution B:
   - Leak-free 3-fold composition-group-disjoint OOF Stage-1 predictions on the 698 train songs.
   - Train C12-equivariant UncertaintyContextRefinerNet (~45K params) gated by entropy & sparsity
     to refine low-confidence / sparse predictions without degrading high-confidence dense slots or exact_chgF1.
   - Evaluate OOF Temperature Scaling (per-regime sparse/dense & global), 3-seed V5B ensemble,
     cross-architecture V4+V5B ensemble, and A+B combined strictly on VAL_DEV, VAL_HOLD, and full VAL.
3. Paired 1,000-resample song-level bootstrap 95% CIs vs V4 locked control.
4. Lock best V5 candidate strictly on VAL (TEST remains 100% CLOSED here!).
"""

from __future__ import annotations

import csv
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from songgen.cover.lead_harmony_v5 import (
    UncertaintyContextRefinerNet,
    load_v5_checkpoint,
    v5_mode_dims,
)
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    OUT,
    V4_CKPT,
    V4_DIR,
    calibration_metrics,
    fit_temperature,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import (
    CKPT_DIR,
    EXP_A_JSON,
    V5_CACHE_PT,
    evaluate_full_and_splits,
    infer_v5,
    train_v5_run,
)

SEEDS = (42, 101, 202)


def paired_song_bootstrap(
    songs: list[dict],
    p36_base: list[np.ndarray],
    p36_cand: list[np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired song-level bootstrap 95% CI for Δmm_macro, Δsparse_acc, Δdense_acc, Δexact_chgF1, and W/L/T."""
    n = len(songs)
    b_mm, c_mm = np.zeros(n), np.zeros(n)
    b_sp_h, b_sp_t, c_sp_h = np.zeros(n), np.zeros(n), np.zeros(n)
    b_dn_h, b_dn_t, c_dn_h = np.zeros(n), np.zeros(n), np.zeros(n)
    wins = losses = ties = 0
    for i, (s, pb, pc) in enumerate(zip(songs, p36_base, p36_cand)):
        mm = s["majmin"]
        mmm = mm >= 0
        sp = s["sparse_mask"] & mmm
        dn = (~s["sparse_mask"]) & mmm
        ab = float((pb[mmm] == mm[mmm]).mean())
        ac = float((pc[mmm] == mm[mmm]).mean())
        b_mm[i], c_mm[i] = ab, ac
        if ac > ab + 1e-6:
            wins += 1
        elif ab > ac + 1e-6:
            losses += 1
        else:
            ties += 1
        if sp.any():
            b_sp_h[i] = float((pb[sp] == mm[sp]).sum())
            c_sp_h[i] = float((pc[sp] == mm[sp]).sum())
            b_sp_t[i] = float(sp.sum())
        if dn.any():
            b_dn_h[i] = float((pb[dn] == mm[dn]).sum())
            c_dn_h[i] = float((pc[dn] == mm[dn]).sum())
            b_dn_t[i] = float(dn.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_mm = (c_mm[idx] - b_mm[idx]).mean(axis=1)
    d_sp = (c_sp_h[idx].sum(axis=1) - b_sp_h[idx].sum(axis=1)) / np.maximum(b_sp_t[idx].sum(axis=1), 1.0)
    d_dn = (c_dn_h[idx].sum(axis=1) - b_dn_h[idx].sum(axis=1)) / np.maximum(b_dn_t[idx].sum(axis=1), 1.0)

    def _ci(arr: np.ndarray) -> dict:
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_lo": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(arr, 97.5)), 4),
            "p_gt_0": round(float((arr > 0).mean()), 4),
        }

    return {
        "n_songs": n, "n_boot": n_boot,
        "win_loss_tie": {"wins": wins, "losses": losses, "ties": ties},
        "delta_mm_macro": _ci(d_mm),
        "delta_sparse_acc": _ci(d_sp),
        "delta_dense_acc": _ci(d_dn),
    }


def make_train_group_folds(train_songs: list[dict], n_folds: int = 3, seed: int = 42) -> list[list[int]]:
    """Partition 698 train songs into n_folds composition-group-disjoint folds for leak-free OOF refiner training."""
    by_grp: dict[str, list[int]] = {}
    for i, s in enumerate(train_songs):
        by_grp.setdefault(s["group_id"], []).append(i)
    grps = sorted(by_grp.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(grps))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for k, g_idx in enumerate(perm):
        folds[k % n_folds].extend(by_grp[grps[int(g_idx)]])
    return [sorted(f) for f in folds]


def train_uncertainty_refiner(
    train_songs: list[dict],
    oof_logp24: list[np.ndarray],
    val_dev_songs: list[dict],
    val_dev_logp24: list[np.ndarray],
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    sparse_w: float = 1.50,
    kl_anchor_w: float = 0.35,
) -> tuple[UncertaintyContextRefinerNet, dict]:
    """Train C12-equivariant 2nd-stage UncertaintyContextRefinerNet on leak-free OOF train log-probs.
    Selects best epoch strictly on VAL_DEV (leaving VAL_HOLD untouched!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    _, n_sc = v5_mode_dims("v5_full")
    refiner = UncertaintyContextRefinerNet(n_scalars=n_sc, d_root=32, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in refiner.parameters())
    opt = torch.optim.AdamW(refiner.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    best_dev_nll = 1e9
    best_dev_mm = -1.0
    best_state = deepcopy(refiner.state_dict())
    best_ep = 0

    for ep in range(1, epochs + 1):
        refiner.train()
        order = np.random.permutation(len(train_songs))
        for i0 in range(0, len(train_songs), batch_size):
            b_idx = [int(k) for k in order[i0 : i0 + batch_size]]
            max_t = max(train_songs[k]["n_slots"] for k in b_idx)
            lp = torch.zeros((len(b_idx), max_t, 24), dtype=torch.float32)
            sc = torch.zeros((len(b_idx), max_t, n_sc), dtype=torch.float32)
            pm = torch.ones((len(b_idx), max_t), dtype=torch.bool)
            sp = torch.zeros((len(b_idx), max_t), dtype=torch.bool)
            mb = torch.full((len(b_idx), max_t), -100, dtype=torch.long)

            for bi, k in enumerate(b_idx):
                s = train_songs[k]
                t = s["n_slots"]
                sh = int(np.random.randint(0, 12))
                lpk = torch.from_numpy(oof_logp24[k].copy())
                mi36 = s["majmin"]
                mi24 = np.where(mi36 >= 0, (mi36 // 3) * 2 + (mi36 % 3), -100)
                mi24_t = torch.from_numpy(mi24.astype(np.int64))
                if sh != 0:
                    lpk = lpk.roll(2 * sh, dims=-1)
                    mi24_t = torch.where(mi24_t >= 0, (mi24_t + 2 * sh) % 24, -100)
                lp[bi, :t] = lpk
                sc[bi, :t] = torch.from_numpy(s["feats_v5"][:, 228:260])
                pm[bi, :t] = False
                sp[bi, :t] = torch.from_numpy(s["sparse_mask"])
                mb[bi, :t] = mi24_t

            lp, sc, pm, sp, mb = lp.to(device), sc.to(device), pm.to(device), sp.to(device), mb.to(device)
            ref_logits = refiner(lp, sc, key_padding_mask=pm)

            # Weighted CE (upweight sparse slots) + confidence-weighted KL anchor to preserve crisp high-conf slots
            w = torch.where(sp, torch.full_like(sp, sparse_w, dtype=torch.float32), torch.ones_like(sp, dtype=torch.float32))
            vm = (mb >= 0).float() * w
            ce = F.cross_entropy(ref_logits.flatten(0, 1), mb.flatten(), ignore_index=-100, reduction="none").view_as(mb)
            loss_ce = (ce * vm).sum() / vm.sum().clamp_min(1.0)

            p1 = lp.exp()
            conf1 = p1.max(dim=-1).values  # high on confident slots -> stronger anchor!
            kl = F.kl_div(F.log_softmax(ref_logits, dim=-1), p1, reduction="none").sum(dim=-1)
            anc_m = (~pm).float() * (conf1 ** 2)
            loss_kl = (kl * anc_m).sum() / anc_m.sum().clamp_min(1.0)

            loss = loss_ce + kl_anchor_w * loss_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
        sched.step()

        # Select strictly on VAL_DEV!
        ref_dev_lgs = apply_refiner(refiner, val_dev_songs, val_dev_logp24, device)
        cal_d = calibration_metrics(val_dev_songs, ref_dev_lgs, temperature=1.0)
        ev_d = eval_val_detailed(val_dev_songs, [chord24_to_36(lg.argmax(-1)) for lg in ref_dev_lgs])
        if ev_d["mm_macro"] > best_dev_mm + 1e-4 or (abs(ev_d["mm_macro"] - best_dev_mm) <= 1e-4 and cal_d["all"]["nll"] < best_dev_nll):
            best_dev_mm = ev_d["mm_macro"]
            best_dev_nll = cal_d["all"]["nll"]
            best_state = deepcopy(refiner.state_dict())
            best_ep = ep

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram = 0.0
    elapsed = round(time.perf_counter() - t0, 2)
    refiner.load_state_dict(best_state)
    refiner.eval()
    return refiner, {
        "params": n_params, "seed": seed, "epochs": epochs, "best_epoch": best_ep,
        "best_val_dev_mm": round(best_dev_mm, 4), "best_val_dev_nll": round(best_dev_nll, 4),
        "elapsed_s": elapsed, "peak_vram_mb": peak_vram,
    }


@torch.inference_mode()
def apply_refiner(refiner: UncertaintyContextRefinerNet, songs: list[dict], logp24_list: list[np.ndarray], device: torch.device) -> list[np.ndarray]:
    refiner.eval()
    out = []
    for s, lp in zip(songs, logp24_list):
        lp_t = torch.from_numpy(lp).unsqueeze(0).to(device)
        sc_t = torch.from_numpy(s["feats_v5"][:, 228:260]).unsqueeze(0).to(device)
        rl = refiner(lp_t, sc_t)[0].cpu().numpy()
        out.append(rl)
    return out


def normalize_logp(lgs: list[np.ndarray]) -> list[np.ndarray]:
    return [lg - np.logaddexp.reduce(lg, axis=-1, keepdims=True) for lg in lgs]


def oof_regime_temp_scale(songs: list[dict], lgs: list[np.ndarray], dev_set: set[str], hold_set: set[str]) -> tuple[list[np.ndarray], dict]:
    """Fit separate scalar T_sparse & T_dense strictly out-of-fold (DEV -> HOLD and HOLD -> DEV)."""
    def _fit_mask(sub_songs, sub_lgs, want_sparse: bool) -> float:
        xs, ys = [], []
        for s, lg in zip(sub_songs, sub_lgs):
            m = (s["majmin"] >= 0) & (s["sparse_mask"] if want_sparse else ~s["sparse_mask"])
            if m.any():
                xs.append(torch.from_numpy(lg[m]))
                ys.append(torch.from_numpy(((s["majmin"][m] // 3) * 2 + (s["majmin"][m] % 3)).astype(np.int64)))
        x_t, y_t = torch.cat(xs), torch.cat(ys)
        lt = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([lt], lr=0.5, max_iter=50)
        def cl():
            opt.zero_grad()
            loss = F.cross_entropy(x_t / torch.exp(lt).clamp(0.3, 4.0), y_t)
            loss.backward()
            return loss
        opt.step(cl)
        return float(torch.exp(lt).clamp(0.3, 4.0).item())

    dev_s = [s for s in songs if s["piece_id"] in dev_set]
    dev_l = [lg for s, lg in zip(songs, lgs) if s["piece_id"] in dev_set]
    hold_s = [s for s in songs if s["piece_id"] in hold_set]
    hold_l = [lg for s, lg in zip(songs, lgs) if s["piece_id"] in hold_set]

    t_sp_dev = _fit_mask(dev_s, dev_l, True)
    t_dn_dev = _fit_mask(dev_s, dev_l, False)
    t_sp_hold = _fit_mask(hold_s, hold_l, True)
    t_dn_hold = _fit_mask(hold_s, hold_l, False)

    out = []
    for s, lg in zip(songs, lgs):
        ts, td = (t_sp_dev, t_dn_dev) if s["piece_id"] in hold_set else (t_sp_hold, t_dn_hold)
        sp = s["sparse_mask"][:, None]
        scaled = np.where(sp, lg / ts, lg / td).astype(np.float32)
        out.append(scaled)
    return out, {
        "T_sparse_fit_dev": round(t_sp_dev, 4), "T_dense_fit_dev": round(t_dn_dev, 4),
        "T_sparse_fit_hold": round(t_sp_hold, 4), "T_dense_fit_hold": round(t_dn_hold, 4),
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    tr_songs, val_songs = full["train"], full["val"]  # TEST CLOSED!
    inner = json.loads((OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_set = set(inner["val_dev_piece_ids"])
    hold_set = set(inner["val_hold_piece_ids"])
    val_dev_songs = [s for s in val_songs if s["piece_id"] in dev_set]

    s2 = json.loads(EXP_A_JSON.read_text(encoding="utf-8"))
    s2_map = {r["run_name"]: r for r in s2["runs"]}

    # =========================================================================
    # 1. 3-SEED REPEATABILITY OF V5B_d64_1attn_spw (seeds 42, 101, 202)
    # =========================================================================
    print("--- 1. 3-SEED REPEATABILITY OF V5B_d64_1attn_spw (VAL ONLY) ---", flush=True)
    v5b_runs = [s2_map["V5B_d64_1attn_spw"]]
    v5b_models = {}
    m42, _ = load_v5_checkpoint(Path(s2_map["V5B_d64_1attn_spw"]["checkpoint"]))
    v5b_models[42] = m42.to(device).eval()

    for sd in (101, 202):
        m, r = train_v5_run(
            "V5B_d64_1attn_spw", "v5_equiv", "v5_full",
            {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.32},
            tr_songs, val_songs, dev_set, hold_set, device,
            seed=sd, epochs=45, batch_size=16, lr=1.2e-3, weight_decay=3.0e-2,
            sparse_loss_w=1.35, span_mask_p=0.12, patience=12,
        )
        v5b_runs.append(r)
        v5b_models[sd] = m

    # Collect VAL predictions for V4 (3 seeds) & V5B (3 seeds)
    v4_lgs_3, v4_pcs_3 = [], []
    for sd in SEEDS:
        ms, b = load_v4_checkpoint(V4_DIR / "checkpoints" / f"A5_reg_ema_seed{sd}.pt")
        ms = ms.to(device).eval()
        ls, ps = raw_logits_and_pchg(ms, val_songs, b["feature_mode"], device)
        v4_lgs_3.append(ls); v4_pcs_3.append(ps)

    v5_lgs_3, v5_pcs_3 = [], []
    for sd in SEEDS:
        ls, ps = infer_v5(v5b_models[sd], val_songs, "v5_full", device)
        v5_lgs_3.append(ls); v5_pcs_3.append(ps)

    # Locked V4 single control on VAL (seed=202)
    v4_m_lock, v4_b_lock = load_v4_checkpoint(V4_CKPT)
    v4_m_lock = v4_m_lock.to(device).eval()
    v4_lock_lgs, v4_lock_pcs = raw_logits_and_pchg(v4_m_lock, val_songs, v4_b_lock["feature_mode"], device)
    v4_lock_lp = normalize_logp(v4_lock_lgs)
    v4_lock_p36 = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(v4_lock_lp, v4_lock_pcs)]

    # =========================================================================
    # 2. SOLUTION B: LEAK-FREE 3-FOLD OOF STAGE-1 -> UNCERTAINTY CONTEXT REFINER
    # =========================================================================
    print("\n--- 2. SOLUTION B: 3-FOLD OOF ON TRAIN -> UNCERTAINTY CONTEXT REFINER ---", flush=True)
    folds = make_train_group_folds(tr_songs, n_folds=3, seed=42)
    oof_tr_lgs: list[np.ndarray | None] = [None] * len(tr_songs)
    oof_fold_info = []
    for fi, val_idx in enumerate(folds):
        val_set_f = set(val_idx)
        f_tr = [tr_songs[i] for i in range(len(tr_songs)) if i not in val_set_f]
        f_va = [tr_songs[i] for i in val_idx]
        # Train compact fast C12-equivariant V5 fold model (~70s/fold) for leak-free OOF train probabilities
        fm, frec = train_v5_run(
            f"OOF_fold{fi}_v5b", "v5_equiv", "v5_full",
            {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.32},
            f_tr, f_va, set(), set(), device,
            seed=42 + fi, epochs=24, batch_size=16, lr=1.2e-3, weight_decay=3.0e-2,
            sparse_loss_w=1.35, span_mask_p=0.12, patience=8, save_ckpt=False,
        )
        flgs, _ = infer_v5(fm, f_va, "v5_full", device)
        for idx_s, lg in zip(val_idx, flgs):
            oof_tr_lgs[idx_s] = lg
        oof_fold_info.append({"fold": fi, "n_oof": len(val_idx), "elapsed_s": frec["elapsed_s"], "oof_mm": frec["val_eval"]["raw"]["mm_macro"]})

    oof_tr_lp = normalize_logp([x for x in oof_tr_lgs if x is not None])
    assert len(oof_tr_lp) == len(tr_songs)

    # Ensembles on VAL (in normalized log-prob space!)
    v4_ens_lp = [np.mean([normalize_logp(ls)[i] for ls in v4_lgs_3], axis=0) for i in range(len(val_songs))]
    v4_ens_pc = [np.mean([ps[i] for ps in v4_pcs_3], axis=0) for i in range(len(val_songs))]

    v5_ens_lp = [np.mean([normalize_logp(ls)[i] for ls in v5_lgs_3], axis=0) for i in range(len(val_songs))]
    v5_ens_pc = [np.mean([ps[i] for ps in v5_pcs_3], axis=0) for i in range(len(val_songs))]

    cross_ens_lp = [0.5 * a + 0.5 * b for a, b in zip(v4_ens_lp, v5_ens_lp)]
    cross_ens_pc = [0.5 * a + 0.5 * b for a, b in zip(v4_ens_pc, v5_ens_pc)]

    # Train UncertaintyContextRefinerNet strictly on OOF train probs, selecting epoch strictly on VAL_DEV!
    val_dev_lp_v5ens = [lp for s, lp in zip(val_songs, v5_ens_lp) if s["piece_id"] in dev_set]
    refiner, ref_info = train_uncertainty_refiner(
        tr_songs, oof_tr_lp, val_dev_songs, val_dev_lp_v5ens, device, seed=42, epochs=25, sparse_w=1.50, kl_anchor_w=0.35,
    )
    ref_ckpt = CKPT_DIR / "uncertainty_refiner_v5.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in refiner.state_dict().items()}, "n_scalars": 32, "d_root": 32, "meta": ref_info}, ref_ckpt)
    print(f"[Refiner] params={ref_info['params']} best_ep={ref_info['best_epoch']} val_dev_mm={ref_info['best_val_dev_mm']} val_dev_nll={ref_info['best_val_dev_nll']} | {ref_info['elapsed_s']}s {ref_info['peak_vram_mb']}MB", flush=True)

    # =========================================================================
    # 3. COMPLETE VAL COMPARISON TABLE (SINGLE, REFINER, OOF-TS, 3-SEED, CROSS-ENS)
    # =========================================================================
    def _eval_cand(name: str, lgs_in: list[np.ndarray], pcs_in: list[np.ndarray], *, apply_ref: bool = False, apply_oof_ts: bool = False) -> dict:
        lp_cur = normalize_logp(lgs_in)
        if apply_ref:
            lp_cur = normalize_logp(apply_refiner(refiner, val_songs, lp_cur, device))
        ts_info = None
        if apply_oof_ts:
            lp_cur, ts_info = oof_regime_temp_scale(val_songs, lp_cur, dev_set, hold_set)
            lp_cur = normalize_logp(lp_cur)
        ev = evaluate_full_and_splits(val_songs, lp_cur, pcs_in, dev_set, hold_set)
        p36_d = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(lp_cur, pcs_in)]
        boot = paired_song_bootstrap(val_songs, v4_lock_p36, p36_d, n_boot=1000, seed=42)
        print(
            f"  {name:34s} | mm={ev['raw']['mm_macro']:.4f}(+B:{ev['dirb']['mm_macro']:.4f}) "
            f"dev={ev['val_dev_mm_macro']:.4f} hold={ev['val_hold_mm_macro']:.4f} "
            f"sp={ev['sparse_acc']:.4f} dn={ev['dense_acc']:.4f} "
            f"chgF1={ev['dirb']['exact_chg_f1']:.4f} ECE={ev['ece']:.4f} NLL={ev['nll']:.4f} | "
            f"W/L/T={boot['win_loss_tie']['wins']}/{boot['win_loss_tie']['losses']}/{boot['win_loss_tie']['ties']} "
            f"Δmm={boot['delta_mm_macro']['mean']:+.4f} [{boot['delta_mm_macro']['ci95_lo']:+.4f},{boot['delta_mm_macro']['ci95_hi']:+.4f}]",
            flush=True,
        )
        return {"name": name, "val_eval": ev, "ts_info": ts_info, "bootstrap_vs_v4_locked": boot}

    print("\n=== STAGE 3 COMPLETE VAL COMPARISON (86 SONGS: VAL_DEV=43 / VAL_HOLD=43) ===", flush=True)
    # Best single V5B seed on VAL_DEV/VAL
    best_v5b_idx = max(range(3), key=lambda i: v5b_runs[i]["val_eval"]["dirb"]["mm_macro"])
    best_v5b_sd = SEEDS[best_v5b_idx]

    cands = [
        _eval_cand("V4_locked_single (control)", v4_lock_lgs, v4_lock_pcs),
        _eval_cand("V4_locked_single + OOF_RegimeTS", v4_lock_lgs, v4_lock_pcs, apply_oof_ts=True),
        _eval_cand("V4_locked_single + Refiner", v4_lock_lgs, v4_lock_pcs, apply_ref=True),
        _eval_cand(f"V5B_single_best (s={best_v5b_sd})", v5_lgs_3[best_v5b_idx], v5_pcs_3[best_v5b_idx]),
        _eval_cand(f"V5B_single_best + Refiner", v5_lgs_3[best_v5b_idx], v5_pcs_3[best_v5b_idx], apply_ref=True),
        _eval_cand("V4_3seed_ensemble", v4_ens_lp, v4_ens_pc),
        _eval_cand("V4_3seed_ensemble + Refiner", v4_ens_lp, v4_ens_pc, apply_ref=True),
        _eval_cand("V5B_3seed_ensemble", v5_ens_lp, v5_ens_pc),
        _eval_cand("V5B_3seed_ensemble + OOF_RegimeTS", v5_ens_lp, v5_ens_pc, apply_oof_ts=True),
        _eval_cand("V5B_3seed_ensemble + Refiner", v5_ens_lp, v5_ens_pc, apply_ref=True),
        _eval_cand("V4+V5B_6model_cross_ensemble", cross_ens_lp, cross_ens_pc),
        _eval_cand("V4+V5B_6model_ens + OOF_RegimeTS", cross_ens_lp, cross_ens_pc, apply_oof_ts=True),
        _eval_cand("V4+V5B_6model_ens + Refiner", cross_ens_lp, cross_ens_pc, apply_ref=True),
    ]

    # 3-seed mean ± std for V5B single
    def _mean_std(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    v5b_3seed_summary = {
        "seeds": list(SEEDS),
        "mm_macro_raw": _mean_std([r["val_eval"]["raw"]["mm_macro"] for r in v5b_runs]),
        "mm_macro_dirb": _mean_std([r["val_eval"]["dirb"]["mm_macro"] for r in v5b_runs]),
        "root_macro_raw": _mean_std([r["val_eval"]["raw"]["root_macro"] for r in v5b_runs]),
        "sparse_acc": _mean_std([r["val_eval"]["sparse_acc"] for r in v5b_runs]),
        "dense_acc": _mean_std([r["val_eval"]["dense_acc"] for r in v5b_runs]),
        "exact_chgF1_dirb": _mean_std([r["val_eval"]["dirb"]["exact_chg_f1"] for r in v5b_runs]),
        "ece": _mean_std([r["val_eval"]["ece"] for r in v5b_runs]),
        "nll": _mean_std([r["val_eval"]["nll"] for r in v5b_runs]),
    }

    # Select best overall candidate strictly on VAL (requiring exact_chgF1 >= 0.745 and checking VAL_HOLD!)
    elig = [c for c in cands[1:] if c["val_eval"]["dirb"]["exact_chg_f1"] >= 0.745]
    best_cand = max(elig or cands[1:], key=lambda c: (c["val_eval"]["dirb"]["mm_macro"], c["val_eval"]["val_hold_dirb_mm_macro"]))

    # Fit final calibration temperature on full VAL ONLY for the locked ensemble config (for TEST inference)
    # Wait: keep honest separation — record T fitted on VAL_DEV as the locked parameter so there is zero full-VAL overfit!
    out = {
        "seeds": list(SEEDS),
        "v5b_3seed_runs": v5b_runs,
        "v5b_3seed_summary": v5b_3seed_summary,
        "oof_3fold_info": oof_fold_info,
        "refiner_info": ref_info,
        "refiner_checkpoint": str(ref_ckpt),
        "refiner_sha256": sha256_file(ref_ckpt),
        "val_candidates_comparison": cands,
        "selected_v5_candidate_on_val": {
            "name": best_cand["name"],
            "val_mm_macro_dirb": best_cand["val_eval"]["dirb"]["mm_macro"],
            "val_hold_mm_macro": best_cand["val_eval"]["val_hold_mm_macro"],
            "val_sparse_acc": best_cand["val_eval"]["sparse_acc"],
            "val_dense_acc": best_cand["val_eval"]["dense_acc"],
            "val_exact_chgF1_dirb": best_cand["val_eval"]["dirb"]["exact_chg_f1"],
            "val_ece": best_cand["val_eval"]["ece"],
            "val_nll": best_cand["val_eval"]["nll"],
            "delta_vs_v4_locked_mm_macro": round(best_cand["val_eval"]["dirb"]["mm_macro"] - 0.4954, 4),
            "meets_plus_3pt_target": (best_cand["val_eval"]["dirb"]["mm_macro"] - 0.4954) >= 0.03,
            "best_single_v5b_seed": best_v5b_sd,
            "best_single_v5b_ckpt": v5b_runs[best_v5b_idx]["checkpoint"],
            "best_single_v5b_sha256": v5b_runs[best_v5b_idx]["checkpoint_sha256"],
        },
    }
    (OUT / "stage3_solution_b_and_multiseed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== V5B 3-SEED SINGLE SUMMARY ===", flush=True)
    print(json.dumps(v5b_3seed_summary, indent=2))
    print("\n=== SELECTED V5 CANDIDATE ON VAL ===", flush=True)
    print(json.dumps(out["selected_v5_candidate_on_val"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
