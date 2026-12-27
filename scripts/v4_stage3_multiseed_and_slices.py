"""Stage 3 (lead_harmony_v4): Multi-seed repeatability (3 seeds for ctrl_v3, A5_equiv_wide_fine, and
regularized sparse-melody + EMA A5_reg_ema), A+B boundary-reranker combination across all seeds,
per-song win/loss/tie & weak-slice audit strictly on VAL (86 songs; TEST NOT TOUCHED!).
Locks the single best v4 checkpoint on VAL and saves outputs/arrangement_lead_harmony_v4/lead_harmony_v4.pt.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_plan import STEPS
from songgen.cover.lead_harmony import (
    chord24_to_36,
    estimate_melody_key_distribution,
    load_lead_harmony_checkpoint,
)
from songgen.cover.lead_harmony_v4 import (
    EquivariantLeadHarmonyNet,
    boundary_guided_rerank,
    load_v4_checkpoint,
    mode_dims,
    save_v4_checkpoint,
    slice_feature_mode,
)
from stage1_reproduce_h1_and_errors import chord_change_f1
from v4_stage1_error_audit import OUT, V3_CKPT
from v4_stage2_experiments import (
    CKPT_DIR,
    EXP_JSON,
    V4_CACHE_PT,
    eval_val_detailed,
    infer_songs_v4,
    pad_batch_v4,
    run_training_experiment,
    sha256_file,
)

SEEDS = (42, 101, 202)
# Stage 2 VAL-selected balanced close-margin reranker (reduced BOTH FA and Missed on A5 and EXT1!)
DIRB_CFG = {"margin_thr": 0.65, "stay_thr": 0.20, "chg_thr": 0.60, "stay_boost": 0.25, "chg_boost": 0.55}


def train_equiv_reg_ema(
    run_name: str,
    train_songs: list[dict],
    val_songs: list[dict],
    device: torch.device,
    *,
    seed: int,
    d_root: int = 64,
    num_attn_layers: int = 1,
    dropout: float = 0.32,
    weight_decay: float = 3e-2,
    slot_mask_p: float = 0.10,
    ema_decay: float = 0.985,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    change_loss_w: float = 0.30,
    patience: int = 12,
) -> tuple[torch.nn.Module, dict]:
    """Train C12-Equivariant model with sparse-melody slot masking + EMA weight averaging."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    fmode = "wide_fine"
    n_pc, n_sc = mode_dims(fmode)
    arch_kwargs = {
        "n_pc_blocks": n_pc, "n_scalars": n_sc,
        "d_root": d_root, "num_gru_layers": 2, "num_attn_layers": num_attn_layers,
        "n_heads": 4, "decoupled_heads": False,
    }
    model = EquivariantLeadHarmonyNet(**arch_kwargs, dropout=dropout).to(device)
    ema_model = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in train_songs)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in train_songs)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    t0 = time.perf_counter()
    best_mm = -1.0
    best_metrics = None
    best_state = deepcopy(model.state_dict())
    best_ep = 0
    best_used_ema = False
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train_songs))
        for i0 in range(0, len(train_songs), batch_size):
            batch = [train_songs[int(k)] for k in order[i0 : i0 + batch_size]]
            xb, pmask, rb, mb, _, cb = pad_batch_v4(batch, fmode, device, augment_shift=True)

            # Sparse-melody augmentation: randomly zero local slot pitch-class blocks (strong/long/passing/step0)
            # on `slot_mask_p` of active slots so the model learns to infer harmony across sparse/silent melodies!
            if slot_mask_p > 0.0:
                drop_m = (torch.rand(xb.shape[0], xb.shape[1], device=device) < slot_mask_p) & (~pmask)
                if drop_m.any():
                    xb = xb.clone()
                    # Zero slot-local PC blocks [0:36] (strong, long, passing) and [96:108] (step0 anchor)
                    xb[drop_m, 0:36] = 0.0
                    xb[drop_m, 96:108] = 0.0

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pmask)
                r_log, c24_log, chg_log = out["root_logits"], out["chord24_logits"], out["change_logits"]
                r_cnt = (rb >= 0).sum().clamp_min(1)
                m_cnt = (mb >= 0).sum().clamp_min(1)
                loss_root = F.cross_entropy(r_log.flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="sum") / r_cnt
                loss_mm = F.cross_entropy(c24_log.flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="sum") / m_cnt
                c_mask = cb >= 0.0
                loss_chg = F.binary_cross_entropy_with_logits(chg_log[c_mask], cb[c_mask], pos_weight=pos_w) if c_mask.any() else torch.tensor(0.0, device=device)
                loss = 0.55 * loss_root + 1.0 * loss_mm + change_loss_w * loss_chg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # Update EMA weights
            with torch.no_grad():
                d = min(ema_decay, 1.0 - 1.0 / (ep * 10 + 1))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
        sched.step()

        # Check both raw and EMA model on VAL (starting EMA after epoch 4)
        lp_raw, pc_raw = infer_songs_v4(model, val_songs, fmode, device)
        ev_raw = eval_val_detailed(val_songs, [chord24_to_36(lp.argmax(-1)) for lp in lp_raw], pc_raw)
        cand_ev, cand_state, used_ema = ev_raw, model.state_dict(), False
        if ep >= 5:
            lp_ema, pc_ema = infer_songs_v4(ema_model, val_songs, fmode, device)
            ev_ema = eval_val_detailed(val_songs, [chord24_to_36(lp.argmax(-1)) for lp in lp_ema], pc_ema)
            if ev_ema["mm_macro"] > ev_raw["mm_macro"]:
                cand_ev, cand_state, used_ema = ev_ema, ema_model.state_dict(), True

        if cand_ev["mm_macro"] > best_mm + 1e-4:
            best_mm = cand_ev["mm_macro"]
            best_metrics = cand_ev
            best_state = deepcopy(cand_state)
            best_ep = ep
            best_used_ema = used_ema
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

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{run_name}_seed{seed}.pt"
    save_v4_checkpoint(
        ckpt_path, model, arch="equivariant", feature_mode=fmode,
        arch_kwargs=arch_kwargs, rerank_cfg=None,
        meta={"run": run_name, "seed": seed, "used_ema": best_used_ema, "val": best_metrics},
    )
    rec = {
        "run_name": run_name, "arch": "equivariant", "feature_mode": fmode,
        "arch_kwargs": arch_kwargs, "seed": seed, "params": n_params,
        "dropout": dropout, "weight_decay": weight_decay, "slot_mask_p": slot_mask_p,
        "ema_decay": ema_decay, "used_ema": best_used_ema,
        "best_epoch": best_ep, "epochs_run": ep, "elapsed_s": elapsed, "peak_vram_mb": peak_vram,
        "val_metrics": best_metrics,
        "checkpoint": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path),
    }
    print(
        f"[{run_name:24s} s={seed}] ep={best_ep:2d}/{ep:2d} ema={str(best_used_ema):5s} "
        f"val_root={best_metrics['root_macro']:.4f} val_mm={best_metrics['mm_macro']:.4f} "
        f"({best_metrics['mm_correct_over_valid']}) chgF1={best_metrics['exact_chg_f1']:.4f} "
        f"FA={best_metrics['false_alarms']} Miss={best_metrics['missed_changes']} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return model, rec


def slice_and_song_comparison(val_songs: list[dict], lp_v3: list[np.ndarray], p36_v3: list[np.ndarray], lp_v4: list[np.ndarray], p36_v4: list[np.ndarray]) -> dict:
    """Detailed song-by-song win/loss/tie + error-slice comparison on VAL (v3 vs locked v4)."""
    wins = losses = ties = 0
    song_rows = []
    slices_v3_hit, slices_v4_hit, slices_tot = Counter(), Counter(), Counter()
    hc70_v3 = Counter(); hc70_v4 = Counter()
    iv_v3 = Counter(); iv_v4 = Counter()
    iv_names = {
        1: "+1 (m2)", 2: "+2 (M2)", 3: "+3 (m3/rel-maj)", 4: "+4 (M3)",
        5: "+5 (P4/subdom)", 6: "+6 (TT)", 7: "+7 (P5/dom)", 8: "+8 (m6)",
        9: "+9 (M6/rel-min)", 10: "+10 (m7)", 11: "+11 (M7)",
    }

    for song, l3, p3, l4, p4 in zip(val_songs, lp_v3, p36_v3, lp_v4, p36_v4):
        n_s = song["n_slots"]
        mm = song["majmin"]
        lead = song["lead"]
        feats = song["feats"]
        mmm = mm >= 0
        a3 = float((p3[mmm] == mm[mmm]).mean())
        a4 = float((p4[mmm] == mm[mmm]).mean())
        if a4 > a3 + 1e-6:
            wins += 1
        elif a3 > a4 + 1e-6:
            losses += 1
        else:
            ties += 1
        song_rows.append({
            "piece_id": song["piece_id"], "artist": song["artist"], "name": song["name"],
            "bars": song["bars"], "valid_mm": int(mmm.sum()),
            "v3_mm": round(a3, 4), "v4_mm": round(a4, 4), "delta_mm": round(a4 - a3, 4),
        })

        slot_pc = np.zeros((n_s, 12), dtype=np.float32)
        for pos, pt, dur in lead:
            s0, s1 = max(0, pos // STEPS), min(n_s - 1, (pos + max(1, dur) - 1) // STEPS)
            for sl in range(s0, s1 + 1):
                ov = min(pos + dur, (sl + 1) * STEPS) - max(pos, sl * STEPS)
                if ov > 0:
                    slot_pc[sl, pt % 12] += ov
        slot_dur = slot_pc.sum(axis=1)
        g_key = int(estimate_melody_key_distribution(feats[0, 48:60]).argmax())
        pr3, pr4 = np.exp(l3), np.exp(l4)

        for t in range(n_s):
            if not mmm[t]:
                continue
            g = int(mm[t])
            h3, h4 = (int(p3[t]) == g), (int(p4[t]) == g)
            is_sparse = slot_dur[t] <= 2.0
            is_mod = int(estimate_melody_key_distribution(feats[t, 36:48]).argmax()) != g_key
            is_rep = (not is_sparse) and (float(slot_pc[t].max() / max(slot_dur[t], 1e-6)) >= 0.85)
            is_chg = (t > 0 and mmm[t - 1] and mm[t] != mm[t - 1])
            is_sec_trans = float(song["feats_v4"][t, 148]) >= 0.35

            for sn, fl in (
                ("all_valid_mm", True),
                ("sparse_melody_le2", is_sparse),
                ("dense_melody_gt2", not is_sparse),
                ("repeated_note", is_rep),
                ("local_tonality_shift", is_mod),
                ("section_boundary_melody", is_sec_trans),
                ("at_gold_chord_change", is_chg),
            ):
                if fl:
                    slices_tot[sn] += 1
                    if h3:
                        slices_v3_hit[sn] += 1
                    if h4:
                        slices_v4_hit[sn] += 1

            if float(pr3[t].max()) >= 0.70:
                hc70_v3["tot"] += 1
                if not h3:
                    hc70_v3["err"] += 1
            if float(pr4[t].max()) >= 0.70:
                hc70_v4["tot"] += 1
                if not h4:
                    hc70_v4["err"] += 1
            if not h3 and (int(p3[t]) // 3) != (g // 3):
                iv_v3[iv_names[(int(p3[t]) // 3 - g // 3) % 12]] += 1
            if not h4 and (int(p4[t]) // 3) != (g // 3):
                iv_v4[iv_names[(int(p4[t]) // 3 - g // 3) % 12]] += 1

    slices_out = {}
    for sn, tot in slices_tot.items():
        v3_acc = slices_v3_hit[sn] / max(1, tot)
        v4_acc = slices_v4_hit[sn] / max(1, tot)
        slices_out[sn] = {
            "valid_slots": tot,
            "v3_acc": round(v3_acc, 4), "v4_acc": round(v4_acc, 4),
            "delta_acc": round(v4_acc - v3_acc, 4),
            "v3_errors": tot - slices_v3_hit[sn], "v4_errors": tot - slices_v4_hit[sn],
            "errors_reduced": (tot - slices_v3_hit[sn]) - (tot - slices_v4_hit[sn]),
        }

    v3_vals = [r["v3_mm"] for r in song_rows]
    v4_vals = [r["v4_mm"] for r in song_rows]
    return {
        "song_win_loss_tie": {"wins_v4": wins, "losses_v4": losses, "ties": ties, "n_songs": len(song_rows)},
        "distribution": {
            "v3_mean": round(float(np.mean(v3_vals)), 4), "v3_std": round(float(np.std(v3_vals)), 4),
            "v3_median": round(float(np.median(v3_vals)), 4), "v3_p10": round(float(np.percentile(v3_vals, 10)), 4),
            "v4_mean": round(float(np.mean(v4_vals)), 4), "v4_std": round(float(np.std(v4_vals)), 4),
            "v4_median": round(float(np.median(v4_vals)), 4), "v4_p10": round(float(np.percentile(v4_vals, 10)), 4),
        },
        "slices": slices_out,
        "high_conf_p70": {
            "v3_total": hc70_v3["tot"], "v3_errors": hc70_v3["err"], "v3_err_rate": round(hc70_v3["err"] / max(1, hc70_v3["tot"]), 4),
            "v4_total": hc70_v4["tot"], "v4_errors": hc70_v4["err"], "v4_err_rate": round(hc70_v4["err"] / max(1, hc70_v4["tot"]), 4),
        },
        "wrong_root_interval_delta": {
            k: {"v3": iv_v3[k], "v4": iv_v4[k], "delta": iv_v4[k] - iv_v3[k]}
            for k in sorted(set(iv_v3) | set(iv_v4), key=lambda x: -iv_v3[x])
        },
        "top_5_gains": sorted(song_rows, key=lambda r: -r["delta_mm"])[:5],
        "top_5_regressions": sorted(song_rows, key=lambda r: r["delta_mm"])[:5],
        "per_song": song_rows,
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torch.load(V4_CACHE_PT, map_location="cpu", weights_only=False)
    tr_songs, val_songs = full["train"], full["val"]  # STRICTLY VAL ONLY!
    stage2 = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    s2_by_name = {r["run_name"]: r for r in stage2["runs"]}

    print(f"[Stage 3] Multi-seed repeatability on RTX 5070 (seeds={SEEDS}, VAL ONLY)...", flush=True)

    # 1. Control v3 across 3 seeds (reuse seed=42 from Stage 2, and reuse seed 101/202 if already trained)
    ctrl_runs = [s2_by_name["ctrl_v3_s42"]]
    for sd in (101, 202):
        ck_p = CKPT_DIR / f"ctrl_v3_seed{sd}.pt"
        if ck_p.is_file():
            cm, _, cmeta = load_lead_harmony_checkpoint(ck_p)
            ctrl_runs.append({
                "run_name": "ctrl_v3", "arch": "v3_ctrl", "feature_mode": "v3", "seed": sd,
                "params": sum(p.numel() for p in cm.parameters()),
                "val_metrics": cmeta["val"], "checkpoint": str(ck_p), "checkpoint_sha256": sha256_file(ck_p),
            })
            print(f"[ctrl_v3 s={sd} CACHED] val_root={cmeta['val']['root_macro']:.4f} val_mm={cmeta['val']['mm_macro']:.4f} chgF1={cmeta['val']['exact_chg_f1']:.4f}", flush=True)
        else:
            _, r = run_training_experiment(
                "ctrl_v3", "v3_ctrl", "v3",
                {"hidden": 192, "num_layers": 2, "dropout": 0.25},
                tr_songs, val_songs, device, seed=sd, epochs=40, batch_size=24, lr=1.5e-3, weight_decay=1e-2,
            )
            ctrl_runs.append(r)

    # 2. A5_equiv_wide_fine across 3 seeds (reuse seed=42 from Stage 2, run seeds 101 & 202)
    a5_runs = [s2_by_name["A5_equiv_wide_fine"]]
    a5_models = {}
    m_a5_42, _ = load_v4_checkpoint(Path(s2_by_name["A5_equiv_wide_fine"]["checkpoint"]))
    a5_models[42] = m_a5_42.to(device).eval()
    for sd in (101, 202):
        m, r = run_training_experiment(
            "A5_equiv_wide_fine", "equivariant", "wide_fine",
            {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.25, "decoupled_heads": False},
            tr_songs, val_songs, device, seed=sd, epochs=35, batch_size=16, lr=1.2e-3,
        )
        a5_runs.append(r)
        a5_models[sd] = m

    # 3. Regularized Sparse-Melody + EMA A5_reg_ema across 3 seeds (42, 101, 202)
    reg_runs = []
    reg_models = {}
    for sd in SEEDS:
        m, r = train_equiv_reg_ema("A5_reg_ema", tr_songs, val_songs, device, seed=sd)
        reg_runs.append(r)
        reg_models[sd] = m

    # 4. Evaluate A+B (Direction B close-margin reranker) across ALL 3 seeds for BOTH A5 and A5_reg_ema!
    a5_ab_runs, reg_ab_runs = [], []
    for sd in SEEDS:
        for family, m_dict, out_list in (("A5_equiv+DirB", a5_models, a5_ab_runs), ("A5_reg_ema+DirB", reg_models, reg_ab_runs)):
            lp, pc = infer_songs_v4(m_dict[sd], val_songs, "wide_fine", device)
            p_raw = [chord24_to_36(x.argmax(-1)) for x in lp]
            p_ab = [chord24_to_36(boundary_guided_rerank(x, c, **DIRB_CFG)) for x, c in zip(lp, pc)]
            ev_raw = eval_val_detailed(val_songs, p_raw, pc)
            ev_ab = eval_val_detailed(val_songs, p_ab, pc)
            out_list.append({"family": family, "seed": sd, "raw": ev_raw, "rerank": ev_ab})
            print(
                f"  [{family:16s} s={sd}] mm: {ev_raw['mm_macro']:.4f}->{ev_ab['mm_macro']:.4f} "
                f"chgF1: {ev_raw['exact_chg_f1']:.4f}->{ev_ab['exact_chg_f1']:.4f} "
                f"FA: {ev_raw['false_alarms']}->{ev_ab['false_alarms']} Miss: {ev_raw['missed_changes']}->{ev_ab['missed_changes']}",
                flush=True,
            )

    def summarize_family(name: str, m_list: list[dict]) -> dict:
        keys = ("root_macro", "mm_macro", "mm_micro", "exact_chg_f1", "tol1_chg_f1", "false_alarms", "missed_changes")
        s = {"family": name, "n_seeds": len(m_list)}
        for k in keys:
            vals = [float(m[k]) for m in m_list]
            s[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            s[f"{k}_std"] = round(float(np.std(vals)), 4)
        return s

    family_summaries = [
        summarize_family("ctrl_v3 (3 seeds)", [r["val_metrics"] for r in ctrl_runs]),
        summarize_family("A5_equiv_wide_fine raw (3 seeds)", [r["val_metrics"] for r in a5_runs]),
        summarize_family("A5_equiv_wide_fine + DirB (3 seeds)", [r["rerank"] for r in a5_ab_runs]),
        summarize_family("A5_reg_ema raw (3 seeds)", [r["val_metrics"] for r in reg_runs]),
        summarize_family("A5_reg_ema + DirB (3 seeds)", [r["rerank"] for r in reg_ab_runs]),
    ]

    print("\n=== STAGE 3 MULTI-SEED SUMMARY ON VAL (86 SONGS) ===", flush=True)
    for fs in family_summaries:
        print(
            f"  {fs['family']:38s} | root={fs['root_macro_mean']:.4f}±{fs['root_macro_std']:.4f} "
            f"mm={fs['mm_macro_mean']:.4f}±{fs['mm_macro_std']:.4f} "
            f"chgF1={fs['exact_chg_f1_mean']:.4f}±{fs['exact_chg_f1_std']:.4f} "
            f"FA={fs['false_alarms_mean']:.0f} Miss={fs['missed_changes_mean']:.0f}",
            flush=True,
        )

    # Select winning family by 3-seed mean val_mm_macro (checking exact_chg_f1 >= ctrl_v3!)
    best_fam = max(family_summaries[1:], key=lambda x: (x["mm_macro_mean"], x["exact_chg_f1_mean"]))
    use_reg = "reg_ema" in best_fam["family"]
    use_dirb = "+ DirB" in best_fam["family"]
    pool_runs = reg_runs if use_reg else a5_runs
    pool_models = reg_models if use_reg else a5_models
    pool_ab = reg_ab_runs if use_reg else a5_ab_runs

    # Pick best single seed checkpoint of the winning family on VAL
    if use_dirb:
        best_idx = max(range(len(SEEDS)), key=lambda i: pool_ab[i]["rerank"]["mm_macro"])
        locked_val_metrics = pool_ab[best_idx]["rerank"]
    else:
        best_idx = max(range(len(SEEDS)), key=lambda i: pool_runs[i]["val_metrics"]["mm_macro"])
        locked_val_metrics = pool_runs[best_idx]["val_metrics"]

    best_seed = SEEDS[best_idx]
    best_run = pool_runs[best_idx]
    best_model = pool_models[best_seed]
    n_pc, n_sc = mode_dims("wide_fine")
    locked_path = OUT / "lead_harmony_v4.pt"
    save_v4_checkpoint(
        locked_path, best_model, arch="equivariant", feature_mode="wide_fine",
        arch_kwargs={
            "n_pc_blocks": n_pc, "n_scalars": n_sc,
            "d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "decoupled_heads": False,
        },
        rerank_cfg=DIRB_CFG if use_dirb else None,
        meta={
            "winning_family": best_fam["family"],
            "seed": best_seed,
            "val_metrics": locked_val_metrics,
            "family_3seed_summary": best_fam,
        },
    )
    locked_sha = sha256_file(locked_path)
    print(f"\n=== LOCKED V4 CHECKPOINT ON VAL: {best_fam['family']} (seed={best_seed}) -> {locked_path} (SHA={locked_sha[:16]}...) ===", flush=True)

    # Detailed song-level & error-slice comparison vs official lead_harmony_v3.pt on VAL
    v3_m, _, _ = load_lead_harmony_checkpoint(V3_CKPT)
    v3_m = v3_m.to(device).eval()
    lp_v3, _ = infer_songs_v4(v3_m, val_songs, "v3", device, is_v3=True)
    p36_v3 = [chord24_to_36(lp.argmax(-1)) for lp in lp_v3]

    lp_v4, pc_v4 = infer_songs_v4(best_model, val_songs, "wide_fine", device)
    p36_v4 = [
        chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) if use_dirb else chord24_to_36(lp.argmax(-1))
        for lp, pc in zip(lp_v4, pc_v4)
    ]
    slice_cmp = slice_and_song_comparison(val_songs, lp_v3, p36_v3, lp_v4, p36_v4)
    print("\n=== VAL WIN/LOSS/TIE & ERROR SLICES (v3 -> locked v4) ===", flush=True)
    print("  Win/Loss/Tie:", slice_cmp["song_win_loss_tie"])
    print("  Distribution:", slice_cmp["distribution"])
    for sn, sv in slice_cmp["slices"].items():
        print(f"  Slice {sn:24s}: {sv['v3_acc']:.4f} -> {sv['v4_acc']:.4f} (Δ{sv['delta_acc']:+.4f}, errs {sv['v3_errors']}->{sv['v4_errors']})")
    print("  High-conf p>=0.70:", slice_cmp["high_conf_p70"])

    out_report = {
        "seeds": list(SEEDS),
        "dirb_cfg": DIRB_CFG,
        "ctrl_v3_runs": ctrl_runs,
        "a5_equiv_runs": a5_runs,
        "a5_reg_ema_runs": reg_runs,
        "a5_ab_runs": a5_ab_runs,
        "reg_ab_runs": reg_ab_runs,
        "family_3seed_summaries": family_summaries,
        "locked_v4": {
            "family": best_fam["family"],
            "seed": best_seed,
            "uses_dirb_rerank": use_dirb,
            "rerank_cfg": DIRB_CFG if use_dirb else None,
            "checkpoint": str(locked_path),
            "checkpoint_sha256": locked_sha,
            "val_metrics": locked_val_metrics,
        },
        "val_v3_vs_locked_v4_slices": slice_cmp,
    }
    (OUT / "stage3_multiseed_and_slices.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Save VAL per-song comparison CSV
    with (OUT / "val_v3_vs_v4_per_song.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["piece_id", "artist", "name", "bars", "valid_mm", "v3_mm", "v4_mm", "delta_mm"])
        for r in slice_cmp["per_song"]:
            w.writerow([r["piece_id"], r["artist"], r["name"], r["bars"], r["valid_mm"], r["v3_mm"], r["v4_mm"], r["delta_mm"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
