"""Stage 2 (lead_harmony_v7): Train & compare Learned Silent-Bar Top-3 Chord Reranker on RTX 5070.

STRICT PROTOCOL:
- Trains ONLY on pure-V4 3-fold OOF predictions on POP909 train (698 songs, v4_oof_3fold_train.pt).
- Evaluates ONLY on POP909 VAL_DEV (43 songs) for architecture & margin threshold selection,
  then compares V4 baseline, VAL_DEV diagnostic rule reference (no retroactive VAL_HOLD rule selection!),
  and the locked learned candidate on untouched VAL_HOLD (43 songs).
- 86 POP909 TEST songs are NEVER loaded or touched!
- Runs:
  1) Short CUDA smoke test (128 spans, 3 epochs) verifying VRAM/speed/loss.
  2) Two controlled pilot arms across 3 seeds (42, 101, 202):
     - Arm A: `rank_only` (top-3 ranking CE only)
     - Arm B: `rank_plus_change_aux` (top-3 ranking CE + auxiliary binary "chord change at boundary?" head)
  3) Selects winning arm & intervention margin threshold strictly on VAL_DEV (requiring exact_chg_f1 >= V4 VAL_DEV
     or showing exact trade-off if no threshold beats both), then evaluates ONCE on untouched VAL_HOLD.
  4) Reports silent-bar top-1, overall mm_macro/mm_micro, exact_chg_f1, FA/Missed, intervened slots,
     strict 0 changes outside silent bars, AND separate `silent_change` vs `silent_hold` accuracy!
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
from songgen.cover.silent_reranker_v7 import (
    SilentBarTop3RerankerNet,
    apply_silent_reranker_to_song,
    extract_silent_top3_spans,
    save_silent_reranker_checkpoint,
)
from v4_stage2_experiments import eval_val_detailed
from v5_stage1_protocol_and_calibration_audit import EXPECTED_V4_SHA, OUT as V5_OUT, V4_CKPT, sha256_file
from v5_stage2_solution_a_ablations import V5_CACHE_PT
from v5_stage3_solution_b_and_multiseed import SEEDS, paired_song_bootstrap
from v6_stage1_top3_and_sparse_subtypes import compute_slot_activity_subtypes
from v7_stage1_v4_oof import OOF_V4_PT, V7_OUT

CKPT_DIR = V7_OUT / "checkpoints"
MARGIN_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80)


def build_labeled_spans(
    songs: list[dict],
    logps: list[np.ndarray],
    pchgs: list[np.ndarray],
    lockeds: list[np.ndarray],
) -> tuple[list[list[dict]], list[np.ndarray]]:
    """Build per-song span lists with gold rank target in {0,1,2} (-100 if gold not in top-3) & change target."""
    all_song_spans: list[list[dict]] = []
    all_silent_masks: list[np.ndarray] = []

    for s, lp, pc, lk in zip(songs, logps, pchgs, lockeds):
        st = compute_slot_activity_subtypes(s)
        sil = st["sparse_empty_full_bar"]
        spans = extract_silent_top3_spans(lp, lk, pc, st["active_steps"], sil)

        mm = s["majmin"]
        t24 = np.where(mm >= 0, (mm // 3) * 2 + (mm % 3), -1)

        for sp in spans:
            slots = sp["slots"]
            cands = sp["candidates"]
            L = len(slots)
            y_rank = np.full(L, -100, dtype=np.int64)
            y_chg = np.full(L, -1.0, dtype=np.float32)
            for i, sl in enumerate(slots):
                sl_i = int(sl)
                g = int(t24[sl_i])
                if g >= 0:
                    for k in range(3):
                        if int(cands[i, k]) == g:
                            y_rank[i] = k
                            break
                    if sl_i > 0 and t24[sl_i - 1] >= 0:
                        y_chg[i] = 1.0 if g != int(t24[sl_i - 1]) else 0.0
            sp["y_rank"] = y_rank
            sp["y_chg"] = y_chg

        all_song_spans.append(spans)
        all_silent_masks.append(sil)
    return all_song_spans, all_silent_masks


def evaluate_predictions_v7(
    songs: list[dict],
    preds24: list[np.ndarray],
    base24: list[np.ndarray],
    silent_masks: list[np.ndarray],
) -> dict:
    """Comprehensive V7 evaluation including silent_change vs silent_hold breakdown & strict outside-silence assertion."""
    p36 = [chord24_to_36(x) for x in preds24]
    b36 = [chord24_to_36(x) for x in base24]
    ev = eval_val_detailed(songs, p36)

    sil_corr = sil_tot = 0
    sil_chg_corr = sil_chg_tot = 0
    sil_hold_corr = sil_hold_tot = 0
    sil_other_tot = 0  # sl == 0 or prev slot unlabeled
    changed_slots = 0
    changed_outside = 0
    intervened_helped = 0
    intervened_hurt = 0
    intervened_neutral = 0

    for s, pr, ba, sm in zip(songs, p36, b36, silent_masks):
        mm = s["majmin"]
        valid = mm >= 0
        sv = sm & valid
        sil_corr += int(((pr == mm) & sv).sum())
        sil_tot += int(sv.sum())

        diff = pr != ba
        changed_slots += int(diff.sum())
        changed_outside += int((diff & (~sm)).sum())

        # Count helped / hurt among valid intervened slots
        for sl in np.flatnonzero(diff & sv):
            p_ok = pr[sl] == mm[sl]
            b_ok = ba[sl] == mm[sl]
            if p_ok and not b_ok:
                intervened_helped += 1
            elif b_ok and not p_ok:
                intervened_hurt += 1
            else:
                intervened_neutral += 1

        # Separate "chord changes inside silence" vs "same chord holds"
        for sl in np.flatnonzero(sv):
            if sl > 0 and mm[sl - 1] >= 0:
                if mm[sl] != mm[sl - 1]:
                    sil_chg_tot += 1
                    if pr[sl] == mm[sl]:
                        sil_chg_corr += 1
                else:
                    sil_hold_tot += 1
                    if pr[sl] == mm[sl]:
                        sil_hold_corr += 1
            else:
                sil_other_tot += 1

    assert changed_outside == 0, f"Modified {changed_outside} slots outside silent bars!"

    # Baseline silent correct for explicit delta
    base_sil_corr = sum(int(((ba == s["majmin"]) & sm & (s["majmin"] >= 0)).sum()) for s, ba, sm in zip(songs, b36, silent_masks))

    ev.update({
        "silent_correct": sil_corr,
        "silent_slots": sil_tot,
        "silent_accuracy": round(sil_corr / max(1, sil_tot), 4),
        "silent_delta_chords_vs_v4": sil_corr - base_sil_corr,
        "silent_change_correct": sil_chg_corr,
        "silent_change_slots": sil_chg_tot,
        "silent_change_accuracy": round(sil_chg_corr / max(1, sil_chg_tot), 4),
        "silent_hold_correct": sil_hold_corr,
        "silent_hold_slots": sil_hold_tot,
        "silent_hold_accuracy": round(sil_hold_corr / max(1, sil_hold_tot), 4),
        "silent_boundary_unlabeled_slots": sil_other_tot,
        "changed_slots": changed_slots,
        "changed_outside_silent_bars": changed_outside,
        "intervened_valid_helped": intervened_helped,
        "intervened_valid_hurt": intervened_hurt,
        "intervened_valid_neutral": intervened_neutral,
    })
    return ev


def pad_span_batch(spans: list[dict], device: torch.device):
    bsz = len(spans)
    max_l = max(len(sp["slots"]) for sp in spans)
    in_dim = spans[0]["features"].shape[-1]
    x = torch.zeros((bsz, max_l, 3, in_dim), dtype=torch.float32)
    vr = torch.zeros((bsz, max_l, 3), dtype=torch.float32)
    yr = torch.full((bsz, max_l), -100, dtype=torch.long)
    yc = torch.full((bsz, max_l), -1.0, dtype=torch.float32)
    for i, sp in enumerate(spans):
        L = len(sp["slots"])
        x[i, :L] = torch.from_numpy(sp["features"])
        vr[i, :L] = torch.from_numpy(sp["v4_rel_logp"])
        yr[i, :L] = torch.from_numpy(sp["y_rank"])
        yc[i, :L] = torch.from_numpy(sp["y_chg"])
    return x.to(device), vr.to(device), yr.to(device), yc.to(device)


def train_reranker_run(
    run_name: str,
    train_spans: list[dict],
    dev_songs: list[dict],
    dev_spans_per_song: list[list[dict]],
    dev_locked: list[np.ndarray],
    dev_silent: list[np.ndarray],
    device: torch.device,
    *,
    seed: int,
    use_change_head: bool,
    aux_change_w: float = 0.40,
    d_model: int = 48,
    dropout: float = 0.25,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-2,
    patience: int = 10,
    max_spans: int | None = None,
) -> tuple[SilentBarTop3RerankerNet, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    tr = train_spans[:max_spans] if max_spans is not None else train_spans
    model = SilentBarTop3RerankerNet(d_model=d_model, dropout=dropout, use_change_head=use_change_head).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Positive class weight for auxiliary change head on train silent spans
    pos_c = sum(float((sp["y_chg"] == 1.0).sum()) for sp in tr)
    neg_c = sum(float((sp["y_chg"] == 0.0).sum()) for sp in tr)
    pos_w = torch.tensor([min(4.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)

    t0 = time.perf_counter()
    best_dev_nll = 1e9
    best_ep = 0
    best_state = deepcopy(model.state_dict())
    no_imp = 0

    # Pre-flatten VAL_DEV spans for fast epoch-level rank NLL early stopping (strictly on VAL_DEV!)
    dev_flat_spans = [sp for s_sp in dev_spans_per_song for sp in s_sp]

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(tr))
        for i0 in range(0, len(tr), batch_size):
            batch = [tr[int(k)] for k in order[i0 : i0 + batch_size]]
            xb, vrb, yrb, ycb = pad_span_batch(batch, device)
            out = model(xb, vrb)
            r_log = out["rank_logits"]
            mask_r = yrb >= 0
            loss_rank = F.cross_entropy(r_log[mask_r], yrb[mask_r]) if mask_r.any() else torch.tensor(0.0, device=device)

            if use_change_head and "change_logits" in out:
                mask_c = ycb >= 0.0
                loss_chg = (
                    F.binary_cross_entropy_with_logits(out["change_logits"][mask_c], ycb[mask_c], pos_weight=pos_w)
                    if mask_c.any()
                    else torch.tensor(0.0, device=device)
                )
                loss = loss_rank + aux_change_w * loss_chg
            else:
                loss = loss_rank

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Check VAL_DEV ranking NLL (only on valid gold-in-top-3 silent slots of VAL_DEV!)
        model.eval()
        with torch.inference_mode():
            nll_sum = 0.0
            nll_cnt = 0
            for sp in dev_flat_spans:
                yr = sp["y_rank"]
                m = yr >= 0
                if not m.any():
                    continue
                x = torch.from_numpy(sp["features"]).unsqueeze(0).to(device)
                vr = torch.from_numpy(sp["v4_rel_logp"]).unsqueeze(0).to(device)
                rl = model(x, vr)["rank_logits"][0][torch.from_numpy(m).to(device)]
                yt = torch.from_numpy(yr[m]).to(device)
                nll_sum += float(F.cross_entropy(rl, yt, reduction="sum").item())
                nll_cnt += int(m.sum())
            dev_nll = nll_sum / max(1, nll_cnt)

        if dev_nll < best_dev_nll - 1e-4:
            best_dev_nll = dev_nll
            best_ep = ep
            best_state = deepcopy(model.state_dict())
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

    # Sweep margin_tau STRICTLY on VAL_DEV
    dev_base_ev = evaluate_predictions_v7(dev_songs, dev_locked, dev_locked, dev_silent)
    tau_sweep = []
    for tau in MARGIN_GRID:
        preds = [apply_silent_reranker_to_song(model, sp, lk, sm, device, margin_tau=tau)[0]
                 for sp, lk, sm in zip(dev_spans_per_song, dev_locked, dev_silent)]
        ev = evaluate_predictions_v7(dev_songs, preds, dev_locked, dev_silent)
        tau_sweep.append({"margin_tau": tau, **ev})

    # Selection criterion on VAL_DEV:
    # Prefer candidates that DO NOT regress exact_chg_f1 (>= baseline - 0.0005 tolerance for exact tie) and improve silent_accuracy!
    strict_ok = [r for r in tau_sweep if r["exact_chg_f1"] >= dev_base_ev["exact_chg_f1"] and r["silent_correct"] > dev_base_ev["silent_correct"]]
    if strict_ok:
        best_tau_row = max(strict_ok, key=lambda r: (r["silent_correct"], r["exact_chg_f1"], r["mm_macro"], r["margin_tau"]))
        selection_mode = "strict_chg_f1_preserved"
    else:
        # Fallback: best silent_correct among thresholds with exact_chg_f1 >= baseline - 0.002, else keep tau=0.80 (near no-op)
        near_ok = [r for r in tau_sweep if r["exact_chg_f1"] >= dev_base_ev["exact_chg_f1"] - 0.002 and r["silent_correct"] > dev_base_ev["silent_correct"]]
        if near_ok:
            best_tau_row = max(near_ok, key=lambda r: (r["silent_correct"], r["exact_chg_f1"], r["mm_macro"]))
            selection_mode = "near_chg_f1_within_0.002"
        else:
            best_tau_row = max(tau_sweep, key=lambda r: (r["exact_chg_f1"], r["silent_correct"], r["margin_tau"]))
            selection_mode = "fallback_no_strict_gain"

    info = {
        "run_name": run_name,
        "seed": seed,
        "params": n_params,
        "use_change_head": use_change_head,
        "aux_change_w": aux_change_w if use_change_head else 0.0,
        "d_model": d_model,
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_dev_rank_nll": round(best_dev_nll, 4),
        "v4_scale_learned": round(float(model.v4_scale.item()), 4),
        "selected_margin_tau_on_dev": best_tau_row["margin_tau"],
        "selection_mode": selection_mode,
        "val_dev_selected_eval": best_tau_row,
        "val_dev_tau_sweep": tau_sweep,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram,
    }
    print(
        f"[{run_name:28s}] sd={seed:3d} aux={str(use_change_head):5s} ep={best_ep:2d} dev_nll={best_dev_nll:.4f} | "
        f"tau={best_tau_row['margin_tau']:.2f} ({selection_mode}) | "
        f"DEV sil={best_tau_row['silent_correct']}/{best_tau_row['silent_slots']} ({best_tau_row['silent_delta_chords_vs_v4']:+d}) "
        f"mm={best_tau_row['mm_macro']:.4f} chgF1={best_tau_row['exact_chg_f1']:.4f} "
        f"int={best_tau_row['changed_slots']} (H:{best_tau_row['intervened_valid_helped']}/B:{best_tau_row['intervened_valid_hurt']}) | "
        f"{elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return model, info


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V7 Stage 2] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    assert sha256_file(V4_CKPT) == EXPECTED_V4_SHA

    # Load ONLY train & val (NEVER touch 86 test songs!)
    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs = cache["train"]
    val_songs = cache["val"]
    del cache

    oof = torch.load(OOF_V4_PT, map_location="cpu", weights_only=False)
    assert oof["train_piece_ids"] == [s["piece_id"] for s in train_songs]
    assert oof["val_piece_ids"] == [s["piece_id"] for s in val_songs]

    inner = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_ids = set(inner["val_dev_piece_ids"])
    hold_ids = set(inner["val_hold_piece_ids"])
    dev_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in dev_ids]
    hold_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in hold_ids]
    assert len(dev_idx) == 43 and len(hold_idx) == 43 and not (set(dev_idx) & set(hold_idx))

    print("[V7 Stage 2] Extracting C12-invariant top-3 features on silent full bars...", flush=True)
    tr_spans_per_song, _ = build_labeled_spans(train_songs, oof["train_oof_logp"], oof["train_oof_pchg"], oof["train_oof_locked"])
    val_spans_per_song, val_silent = build_labeled_spans(val_songs, oof["val_v4_logp"], oof["val_v4_pchg"], oof["val_v4_locked"])

    # Keep only train spans containing at least 1 valid gold-in-top-3 slot OR valid change label
    tr_flat_spans = [sp for s_sp in tr_spans_per_song for sp in s_sp if (sp["y_rank"] >= 0).any() or (sp["y_chg"] >= 0.0).any()]
    n_tr_rank_slots = sum(int((sp["y_rank"] >= 0).sum()) for sp in tr_flat_spans)
    n_tr_chg_slots = sum(int((sp["y_chg"] >= 0.0).sum()) for sp in tr_flat_spans)
    print(f"[V7 Stage 2] Train silent spans={len(tr_flat_spans)} (rank_valid_slots={n_tr_rank_slots}, chg_valid_slots={n_tr_chg_slots})", flush=True)

    dev_songs = [val_songs[i] for i in dev_idx]
    dev_spans = [val_spans_per_song[i] for i in dev_idx]
    dev_locked = [oof["val_v4_locked"][i] for i in dev_idx]
    dev_silent = [val_silent[i] for i in dev_idx]

    hold_songs = [val_songs[i] for i in hold_idx]
    hold_spans = [val_spans_per_song[i] for i in hold_idx]
    hold_locked = [oof["val_v4_locked"][i] for i in hold_idx]
    hold_silent = [val_silent[i] for i in hold_idx]

    dev_v4_base = evaluate_predictions_v7(dev_songs, dev_locked, dev_locked, dev_silent)
    hold_v4_base = evaluate_predictions_v7(hold_songs, hold_locked, hold_locked, hold_silent)
    print(
        f"[V4 Baseline] DEV: sil={dev_v4_base['silent_correct']}/{dev_v4_base['silent_slots']} ({dev_v4_base['silent_accuracy']:.4f}) "
        f"[chg={dev_v4_base['silent_change_correct']}/{dev_v4_base['silent_change_slots']}, hold={dev_v4_base['silent_hold_correct']}/{dev_v4_base['silent_hold_slots']}] "
        f"mm={dev_v4_base['mm_macro']:.4f} chgF1={dev_v4_base['exact_chg_f1']:.4f}",
        flush=True,
    )
    print(
        f"[V4 Baseline] HOLD: sil={hold_v4_base['silent_correct']}/{hold_v4_base['silent_slots']} ({hold_v4_base['silent_accuracy']:.4f}) "
        f"[chg={hold_v4_base['silent_change_correct']}/{hold_v4_base['silent_change_slots']}, hold={hold_v4_base['silent_hold_correct']}/{hold_v4_base['silent_hold_slots']}] "
        f"mm={hold_v4_base['mm_macro']:.4f} chgF1={hold_v4_base['exact_chg_f1']:.4f}",
        flush=True,
    )

    # 1. Short CUDA smoke test
    print("\n--- 1. CUDA Smoke Test (128 spans, 3 epochs) ---", flush=True)
    _, smoke_info = train_reranker_run(
        "smoke_reranker_aux", tr_flat_spans, dev_songs, dev_spans, dev_locked, dev_silent, device,
        seed=42, use_change_head=True, epochs=3, max_spans=128,
    )

    # 2. Controlled comparison across 3 seeds (42, 101, 202): Arm A (`rank_only`) vs Arm B (`rank_plus_change_aux`)
    print("\n--- 2. Controlled 3-Seed Pilot: rank_only vs rank_plus_change_aux (selected strictly on VAL_DEV) ---", flush=True)
    arms = {"rank_only": False, "rank_plus_change_aux": True}
    arm_models: dict[str, list[SilentBarTop3RerankerNet]] = {k: [] for k in arms}
    arm_runs: dict[str, list[dict]] = {k: [] for k in arms}

    for arm_name, use_aux in arms.items():
        for sd in SEEDS:
            m, info = train_reranker_run(
                f"V7_{arm_name}_s{sd}", tr_flat_spans, dev_songs, dev_spans, dev_locked, dev_silent, device,
                seed=sd, use_change_head=use_aux, epochs=45, patience=12,
            )
            ckpt_p = CKPT_DIR / f"V7_{arm_name}_s{sd}.pt"
            save_silent_reranker_checkpoint(
                ckpt_p, m, margin_tau=info["selected_margin_tau_on_dev"],
                meta={"arm": arm_name, "seed": sd, "best_epoch": info["best_epoch"], "dev_rank_nll": info["best_dev_rank_nll"]},
            )
            info["ckpt_path"] = str(ckpt_p)
            info["ckpt_sha256"] = sha256_file(ckpt_p)
            arm_models[arm_name].append(m)
            arm_runs[arm_name].append(info)

    # Select winning arm & fixed global margin_tau STRICTLY on VAL_DEV (using mean across the 3 seeds on VAL_DEV!)
    arm_dev_summary = {}
    for arm_name in arms:
        # Also evaluate a single shared margin_tau across all 3 seeds on VAL_DEV so VAL_HOLD uses ONE locked threshold!
        tau_means = []
        for tau in MARGIN_GRID:
            s_corrs, chg_f1s, mms, ints = [], [], [], []
            for r in arm_runs[arm_name]:
                row = [x for x in r["val_dev_tau_sweep"] if x["margin_tau"] == tau][0]
                s_corrs.append(row["silent_correct"])
                chg_f1s.append(row["exact_chg_f1"])
                mms.append(row["mm_macro"])
                ints.append(row["changed_slots"])
            tau_means.append({
                "margin_tau": tau,
                "mean_silent_correct": round(float(np.mean(s_corrs)), 2),
                "mean_silent_delta": round(float(np.mean(s_corrs)) - dev_v4_base["silent_correct"], 2),
                "mean_exact_chg_f1": round(float(np.mean(chg_f1s)), 4),
                "mean_mm_macro": round(float(np.mean(mms)), 4),
                "mean_changed_slots": round(float(np.mean(ints)), 1),
                "all_seeds_chg_f1_ok": all(f >= dev_v4_base["exact_chg_f1"] - 1e-4 for f in chg_f1s),
                "all_seeds_sil_gain": all(c > dev_v4_base["silent_correct"] for c in s_corrs),
            })

        # Select shared tau strictly on VAL_DEV
        strict = [t for t in tau_means if t["mean_exact_chg_f1"] >= dev_v4_base["exact_chg_f1"] and t["mean_silent_delta"] > 0]
        if strict:
            locked_tau = max(strict, key=lambda t: (t["mean_silent_delta"], t["mean_exact_chg_f1"], t["mean_mm_macro"]))
            mode_str = "strict_chg_f1_preserved"
        else:
            near = [t for t in tau_means if t["mean_exact_chg_f1"] >= dev_v4_base["exact_chg_f1"] - 0.002 and t["mean_silent_delta"] > 0]
            if near:
                locked_tau = max(near, key=lambda t: (t["mean_silent_delta"], t["mean_exact_chg_f1"], t["mean_mm_macro"]))
                mode_str = "near_chg_f1_within_0.002"
            else:
                locked_tau = max(tau_means, key=lambda t: (t["mean_exact_chg_f1"], t["mean_silent_delta"], t["margin_tau"]))
                mode_str = "fallback_no_strict_gain"

        arm_dev_summary[arm_name] = {
            "mean_dev_rank_nll": round(float(np.mean([r["best_dev_rank_nll"] for r in arm_runs[arm_name]])), 4),
            "locked_shared_tau_on_dev": locked_tau["margin_tau"],
            "selection_mode": mode_str,
            "locked_dev_3seed_mean": locked_tau,
            "tau_grid_3seed_means": tau_means,
        }
        print(
            f"[ARM DEV 3-seed] {arm_name:22s} | dev_nll={arm_dev_summary[arm_name]['mean_dev_rank_nll']:.4f} | "
            f"locked_tau={locked_tau['margin_tau']:.2f} ({mode_str}) | "
            f"Δsil={locked_tau['mean_silent_delta']:+.2f} mm={locked_tau['mean_mm_macro']:.4f} chgF1={locked_tau['mean_exact_chg_f1']:.4f} "
            f"int={locked_tau['mean_changed_slots']:.1f}",
            flush=True,
        )

    # Pick winning arm strictly on VAL_DEV!
    def _arm_rank_key(nm: str):
        s = arm_dev_summary[nm]
        ok = 1 if s["selection_mode"] == "strict_chg_f1_preserved" else 0
        ld = s["locked_dev_3seed_mean"]
        return (ok, ld["mean_silent_delta"], ld["mean_exact_chg_f1"], -s["mean_dev_rank_nll"])

    selected_arm = max(arms.keys(), key=_arm_rank_key)
    print(f"\n[SELECTED ARM STRICTLY ON VAL_DEV]: {selected_arm} (tau={arm_dev_summary[selected_arm]['locked_shared_tau_on_dev']:.2f})", flush=True)

    # 3. Evaluate BOTH arms (with their VAL_DEV-locked shared tau — ZERO VAL_HOLD tuning!) on UNTOUCHED VAL_HOLD
    print("\n--- 3. Untouched VAL_HOLD Evaluation (43 songs, 1,342 silent slots) ---", flush=True)
    hold_results = {}
    val_full_results = {}
    per_song_rows = []

    for arm_name in arms:
        tau = arm_dev_summary[arm_name]["locked_shared_tau_on_dev"]
        seed_hold_evs = []
        seed_full_evs = []
        hold_preds_by_seed = []
        for si, (sd, m) in enumerate(zip(SEEDS, arm_models[arm_name])):
            h_preds = [apply_silent_reranker_to_song(m, sp, lk, sm, device, margin_tau=tau)[0]
                       for sp, lk, sm in zip(hold_spans, hold_locked, hold_silent)]
            h_ev = evaluate_predictions_v7(hold_songs, h_preds, hold_locked, hold_silent)
            h_boot = paired_song_bootstrap(hold_songs, [chord24_to_36(x) for x in hold_locked], [chord24_to_36(x) for x in h_preds], n_boot=1000, seed=42)
            seed_hold_evs.append({"seed": sd, "margin_tau": tau, "eval": h_ev, "bootstrap_vs_v4": h_boot})
            hold_preds_by_seed.append(h_preds)

            # Full VAL (86 songs) for completeness (clearly separated from VAL_HOLD!)
            f_preds = [apply_silent_reranker_to_song(m, sp, lk, sm, device, margin_tau=tau)[0]
                       for sp, lk, sm in zip(val_spans_per_song, oof["val_v4_locked"], val_silent)]
            f_ev = evaluate_predictions_v7(val_songs, f_preds, oof["val_v4_locked"], val_silent)
            seed_full_evs.append({"seed": sd, "margin_tau": tau, "eval": f_ev})

            print(
                f"  HOLD [{arm_name:20s} s={sd:3d} tau={tau:.2f}] | "
                f"sil={h_ev['silent_correct']}/{h_ev['silent_slots']} ({h_ev['silent_delta_chords_vs_v4']:+d}, {h_ev['silent_accuracy']:.4f}) "
                f"[chg={h_ev['silent_change_correct']}/{h_ev['silent_change_slots']}, hold={h_ev['silent_hold_correct']}/{h_ev['silent_hold_slots']}] | "
                f"mm={h_ev['mm_macro']:.4f} chgF1={h_ev['exact_chg_f1']:.4f} FA/M={h_ev['false_alarms']}/{h_ev['missed_changes']} | "
                f"int={h_ev['changed_slots']} (H:{h_ev['intervened_valid_helped']}/B:{h_ev['intervened_valid_hurt']}) out={h_ev['changed_outside_silent_bars']}",
                flush=True,
            )

        def _mean_ev(ev_list):
            keys = ["silent_correct", "silent_delta_chords_vs_v4", "silent_accuracy", "silent_change_accuracy",
                    "silent_hold_accuracy", "mm_macro", "mm_micro", "exact_chg_f1", "false_alarms", "missed_changes",
                    "changed_slots", "intervened_valid_helped", "intervened_valid_hurt"]
            return {k: {"mean": round(float(np.mean([e["eval"][k] for e in ev_list])), 4),
                        "std": round(float(np.std([e["eval"][k] for e in ev_list])), 4)} for k in keys}

        hold_results[arm_name] = {"locked_tau": tau, "per_seed": seed_hold_evs, "mean_3seed": _mean_ev(seed_hold_evs)}
        val_full_results[arm_name] = {"locked_tau": tau, "per_seed": seed_full_evs, "mean_3seed": _mean_ev(seed_full_evs)}

        # Save per-song VAL_HOLD + VAL_DEV table for selected arm (seed=42 representative)
        if arm_name == selected_arm:
            m_rep = arm_models[arm_name][0]  # seed=42
            for split_nm, idxs in (("VAL_DEV", dev_idx), ("VAL_HOLD", hold_idx)):
                for i in idxs:
                    s = val_songs[i]
                    lk = oof["val_v4_locked"][i]
                    sm = val_silent[i]
                    pr, _ = apply_silent_reranker_to_song(m_rep, val_spans_per_song[i], lk, sm, device, margin_tau=tau)
                    mm = s["majmin"]
                    val_m = mm >= 0
                    sv = sm & val_m
                    p36, b36 = chord24_to_36(pr), chord24_to_36(lk)
                    v4_sil_c = int(((b36 == mm) & sv).sum())
                    v7_sil_c = int(((p36 == mm) & sv).sum())
                    per_song_rows.append({
                        "split": split_nm,
                        "piece_id": s["piece_id"],
                        "group_id": s["group_id"],
                        "valid_slots": int(val_m.sum()),
                        "silent_slots": int(sv.sum()),
                        "v4_mm_acc": round(float((b36[val_m] == mm[val_m]).mean()), 4),
                        "v7_mm_acc": round(float((p36[val_m] == mm[val_m]).mean()), 4),
                        "v4_silent_correct": v4_sil_c,
                        "v7_silent_correct": v7_sil_c,
                        "delta_silent_chords": v7_sil_c - v4_sil_c,
                        "changed_slots": int((pr != lk).sum()),
                        "changed_outside_silent": int(((pr != lk) & (~sm)).sum()),
                    })

    # Write per-song CSV
    csv_p = V7_OUT / "val_per_song_v4_vs_v7_reranker.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_song_rows[0].keys()))
        w.writeheader()
        w.writerows(per_song_rows)

    # Read completed rule baseline strictly for reference (DO NOT re-run or retroactively select!)
    rule_ref = json.loads((V7_OUT / "local_rule_baseline.json").read_text(encoding="utf-8"))

    report = {
        "stage": "V7_stage2_learned_silent_reranker",
        "test_untouched": True,
        "v4_ckpt_sha256": EXPECTED_V4_SHA,
        "smoke_test": {k: v for k, v in smoke_info.items() if k != "val_dev_tau_sweep"},
        "v4_baselines": {"val_dev": dev_v4_base, "val_hold": hold_v4_base},
        "rule_baseline_reference_note": "Completed in local_rule_baseline.json with selected_weight=null (no retroactive VAL_HOLD selection).",
        "rule_baseline_val_dev_summary": [
            {"weight": c["weight"], "silent_correct": c["silent_correct"], "delta_sil": c["silent_correct"] - rule_ref["validation_dev_baseline"]["silent_correct"],
             "mm_macro": c["mm_macro"], "exact_chg_f1": c["exact_chg_f1"], "changed_slots": c["changed_slots"]}
            for c in rule_ref["validation_dev_candidates"]
        ],
        "selected_arm_on_val_dev": selected_arm,
        "selected_tau_on_val_dev": arm_dev_summary[selected_arm]["locked_shared_tau_on_dev"],
        "arm_dev_summaries": arm_dev_summary,
        "arm_runs_meta": {
            arm: [{k: v for k, v in r.items() if k != "val_dev_tau_sweep"} for r in runs]
            for arm, runs in arm_runs.items()
        },
        "val_hold_results": hold_results,
        "val_full_86_results": val_full_results,
        "per_song_csv": str(csv_p),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_p = V7_OUT / "stage2_silent_reranker_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Update STATUS.md
    st_p = V7_OUT / "STATUS.md"
    prev = st_p.read_text(encoding="utf-8") if st_p.is_file() else ""
    mh = hold_results[selected_arm]["mean_3seed"]
    other_arm = "rank_only" if selected_arm == "rank_plus_change_aux" else "rank_plus_change_aux"
    mh_other = hold_results[other_arm]["mean_3seed"]
    add_md = f"""
## Aşama 2 Özeti — Öğrenilmiş Sessiz Ölçü Top-3 Sıralayıcı (`VAL_DEV` seçimi → dokunulmamış `VAL_HOLD`, 3 seed `42/101/202`)
- **VAL_DEV seçimi:** `{selected_arm}` (`tau={arm_dev_summary[selected_arm]['locked_shared_tau_on_dev']:.2f}`, `{arm_dev_summary[selected_arm]['selection_mode']}`).
- **Dokunulmamış `VAL_HOLD` (`43` beste, `1.342` tam sessiz slot):**
  - `V4` kontrol: `sil = {hold_v4_base['silent_correct']}/{hold_v4_base['silent_slots']} ({hold_v4_base['silent_accuracy']:.4f})`, `mm_macro = {hold_v4_base['mm_macro']:.4f}`, `exact_chgF1 = {hold_v4_base['exact_chg_f1']:.4f}` (`FA/M = {hold_v4_base['false_alarms']}/{hold_v4_base['missed_changes']}`).
  - Seçilen `{selected_arm}` (3-seed ort.): `Δsil = {mh['silent_delta_chords_vs_v4']['mean']:+.2f} ± {mh['silent_delta_chords_vs_v4']['std']:.2f}`, `mm_macro = {mh['mm_macro']['mean']:.4f}`, `exact_chgF1 = {mh['exact_chg_f1']['mean']:.4f}`, `changed = {mh['changed_slots']['mean']:.1f}`, sessiz dışı değişim = `0`.
  - Karşılaştırma `{other_arm}` (3-seed ort.): `Δsil = {mh_other['silent_delta_chords_vs_v4']['mean']:+.2f} ± {mh_other['silent_delta_chords_vs_v4']['std']:.2f}`, `mm_macro = {mh_other['mm_macro']['mean']:.4f}`, `exact_chgF1 = {mh_other['exact_chg_f1']['mean']:.4f}`.
- **Toplam Aşama 2 süresi:** `{report['total_elapsed_s']}s`.
"""
    st_p.write_text(prev + add_md, encoding="utf-8")
    print(f"[V7 Stage 2] Saved {out_p} in {report['total_elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
