"""Stage 2 (lead_harmony_v4): Systematic RTX 5070 ablation of Direction A (root & wider/fine melody context,
decoupled root/maj-min loss, C12-equivariant architecture) and Direction B (chord-change boundary head +
close-margin reranker), followed by extended training of the top 1-2 winners strictly on VAL (86 songs).

STRICT LEAKAGE GUARD: The 86 test songs are NEVER loaded or evaluated in this script!
Every run's config, seed, best epoch, VRAM, elapsed time, and VAL metrics are flushed to disk immediately.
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

from songgen.cover.lead_harmony import (
    LEAD_FEAT_DIM,
    LeadHarmonyNet,
    chord24_to_36,
    save_lead_harmony_checkpoint,
    transpose_lead_features,
)
from songgen.cover.lead_harmony_v4 import (
    EquivariantLeadHarmonyNet,
    HybridContextHarmonyNet,
    boundary_guided_rerank,
    extract_lead_v4_full_features,
    mode_dims,
    save_v4_checkpoint,
    slice_feature_mode,
    transpose_mode_features,
)
from stage1_reproduce_h1_and_errors import chord_change_f1
from v4_stage1_error_audit import CACHE_PT as V3_CACHE_PT
from v4_stage1_error_audit import OUT

V4_CACHE_PT = OUT / "pop909_v4_features_cache.pt"
EXP_JSON = OUT / "experiments_stage2.json"
EXP_CSV = OUT / "experiments_stage2.csv"
CKPT_DIR = OUT / "checkpoints"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_or_build_v4_cache() -> dict:
    """Build extended 156-dim strictly melody-only feature cache ONCE for train & val (and test for Stage 4)."""
    if V4_CACHE_PT.is_file():
        return torch.load(V4_CACHE_PT, map_location="cpu", weights_only=False)
    full = torch.load(V3_CACHE_PT, map_location="cpu", weights_only=False)
    for sp in ("train", "val", "test"):
        for s in full[sp]:
            s["feats_v4"] = extract_lead_v4_full_features(s["lead"], s["bars"])
    torch.save(full, V4_CACHE_PT)
    return full


def eval_val_detailed(songs: list[dict], preds36: list[np.ndarray], p_chg_list: list[np.ndarray] | None = None) -> dict:
    """Fast, complete VAL metrics: root, maj/min macro/micro, exact/tol1 change F1, false alarms, missed changes."""
    tot_r_val = tot_r_hit = tot_mm_val = tot_mm_hit = 0
    song_r, song_mm = [], []
    ex_tp = ex_p = ex_g = 0
    t1_tp = t1_p = t1_g = 0
    fa = missed = early1 = late1 = 0
    rr_mm = wrong_r = 0
    # Optional boundary head binary F1 (at threshold 0.5)
    bh_tp = bh_fp = bh_fn = 0

    for idx, (song, pred36) in enumerate(zip(songs, preds36)):
        roots = song["roots"]
        mm = song["majmin"]
        pred_r = pred36 // 3
        rm = roots >= 0
        mmm = mm >= 0
        if rm.any():
            eq_r = pred_r[rm] == roots[rm]
            song_r.append(float(eq_r.mean()))
            tot_r_val += int(rm.sum())
            tot_r_hit += int(eq_r.sum())
        if mmm.any():
            pm, gm = pred36[mmm], mm[mmm]
            eq_m = pm == gm
            song_mm.append(float(eq_m.mean()))
            tot_mm_val += int(mmm.sum())
            tot_mm_hit += int(eq_m.sum())
            miss = ~eq_m
            if miss.any():
                same_r = (pm[miss] // 3) == (gm[miss] // 3)
                wrong_r += int((~same_r).sum())
                rr_mm += int(same_r.sum())

        f0 = chord_change_f1(pred36, mm, mmm, tol=0)
        f1 = chord_change_f1(pred36, mm, mmm, tol=1)
        ex_tp += f0["tp"]; ex_p += f0["pred_changes"]; ex_g += f0["gold_changes"]
        t1_tp += f1["tp"]; t1_p += f1["pred_changes"]; t1_g += f1["gold_changes"]

        n_s = len(mm)
        p_chg = p_chg_list[idx] if p_chg_list is not None else None
        for t in range(1, n_s):
            if not (mmm[t] and mmm[t - 1]):
                continue
            g_c = mm[t] != mm[t - 1]
            p_c = pred36[t] != pred36[t - 1]
            if g_c:
                if not p_c:
                    missed += 1
                if t + 1 < n_s and pred_r[t] == roots[t - 1] and pred_r[t + 1] == roots[t]:
                    late1 += 1
                if pred_r[t - 1] == roots[t] and pred_r[t] == roots[t]:
                    early1 += 1
            elif p_c:
                fa += 1
            if p_chg is not None:
                bh_c = float(p_chg[t]) >= 0.5
                if bh_c and g_c:
                    bh_tp += 1
                elif bh_c and not g_c:
                    bh_fp += 1
                elif (not bh_c) and g_c:
                    bh_fn += 1

    out = {
        "root_macro": round(float(np.mean(song_r)), 4),
        "root_micro": round(tot_r_hit / max(1, tot_r_val), 4),
        "mm_macro": round(float(np.mean(song_mm)), 4),
        "mm_micro": round(tot_mm_hit / max(1, tot_mm_val), 4),
        "mm_correct_over_valid": f"{tot_mm_hit}/{tot_mm_val}",
        "exact_chg_f1": round(2 * ex_tp / max(1, ex_p + ex_g), 4),
        "tol1_chg_f1": round(2 * t1_tp / max(1, t1_p + t1_g), 4),
        "change_ratio": round(ex_p / max(1, ex_g), 4),
        "false_alarms": fa,
        "missed_changes": missed,
        "early_by_1": early1,
        "late_by_1": late1,
        "wrong_root": wrong_r,
        "right_root_wrong_mm": rr_mm,
    }
    if p_chg_list is not None:
        out["boundary_head_f1_05"] = round(2 * bh_tp / max(1, 2 * bh_tp + bh_fp + bh_fn), 4)
        out["boundary_head_fa"] = bh_fp
        out["boundary_head_missed"] = bh_fn
    return out


def pad_batch_v4(
    batch_songs: list[dict],
    feature_mode: str,
    device: torch.device,
    *,
    augment_shift: bool = True,
) -> tuple:
    bsz = len(batch_songs)
    max_t = max(s["n_slots"] for s in batch_songs)
    n_pc, n_sc = mode_dims(feature_mode)
    in_dim = 12 * n_pc + n_sc

    x = torch.zeros((bsz, max_t, in_dim), dtype=torch.float32)
    pad_mask = torch.ones((bsz, max_t), dtype=torch.bool)
    roots = torch.full((bsz, max_t), -100, dtype=torch.long)
    mm24 = torch.full((bsz, max_t), -100, dtype=torch.long)
    qual = torch.full((bsz, max_t), -100, dtype=torch.long)
    chg = torch.full((bsz, max_t), -1.0, dtype=torch.float32)

    for i, s in enumerate(batch_songs):
        t = s["n_slots"]
        xi = torch.from_numpy(slice_feature_mode(s["feats_v4"], feature_mode).copy())
        ri = torch.from_numpy(s["roots"].copy())
        mi36 = s["majmin"]
        mi24 = np.where(mi36 >= 0, (mi36 // 3) * 2 + (mi36 % 3), -100)
        qi = np.where(mi36 >= 0, mi36 % 3, -100)
        mi24_t = torch.from_numpy(mi24.astype(np.int64))
        qi_t = torch.from_numpy(qi.astype(np.int64))
        if augment_shift:
            sh = int(np.random.randint(0, 12))
            if sh != 0:
                xi = transpose_mode_features(xi, sh, n_pc)
                ri = torch.where(ri >= 0, (ri + sh) % 12, -100)
                mi24_t = torch.where(mi24_t >= 0, (mi24_t + 2 * sh) % 24, -100)
        x[i, :t] = xi
        pad_mask[i, :t] = False
        roots[i, :t] = ri
        mm24[i, :t] = mi24_t
        qual[i, :t] = qi_t
        chg[i, :t] = torch.from_numpy(s["change_lbl"])

    return x.to(device), pad_mask.to(device), roots.to(device), mm24.to(device), qual.to(device), chg.to(device)


@torch.inference_mode()
def infer_songs_v4(model: torch.nn.Module, songs: list[dict], feature_mode: str, device: torch.device, *, is_v3: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
    model.eval()
    lp24_list, pchg_list = [], []
    for s in songs:
        if is_v3:
            x = torch.from_numpy(s["feats"]).unsqueeze(0).to(device)
            _, c24, chg = model(x)
        else:
            xf = slice_feature_mode(s["feats_v4"], feature_mode)
            x = torch.from_numpy(xf).unsqueeze(0).to(device)
            out = model(x)
            c24, chg = out["chord24_logits"], out["change_logits"]
        lp24_list.append(F.log_softmax(c24[0], dim=-1).cpu().numpy())
        pchg_list.append(torch.sigmoid(chg[0]).cpu().numpy())
    return lp24_list, pchg_list


def build_model(arch: str, feature_mode: str, arch_kwargs: dict) -> torch.nn.Module:
    if arch == "v3_ctrl":
        return LeadHarmonyNet(in_dim=LEAD_FEAT_DIM, **arch_kwargs)
    n_pc, n_sc = mode_dims(feature_mode)
    if arch == "hybrid":
        return HybridContextHarmonyNet(n_pc, n_sc, **arch_kwargs)
    if arch == "equivariant":
        return EquivariantLeadHarmonyNet(n_pc, n_sc, **arch_kwargs)
    raise ValueError(arch)


def run_training_experiment(
    run_name: str,
    arch: str,
    feature_mode: str,
    arch_kwargs: dict,
    train_songs: list[dict],
    val_songs: list[dict],
    device: torch.device,
    *,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-2,
    root_loss_w: float = 0.55,
    qual_cond_loss_w: float = 0.0,
    change_loss_w: float = 0.15,
    label_smoothing: float = 0.04,
    max_songs: int | None = None,
    patience: int = 10,
    use_amp: bool = True,
    save_ckpt: bool = True,
) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    is_v3 = arch == "v3_ctrl"
    model = build_model(arch, feature_mode, arch_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    tr = train_songs[:max_songs] if max_songs is not None else train_songs

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Precompute boundary positive weight on train for balanced change loss
    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in tr)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in tr)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)

    t0 = time.perf_counter()
    best_mm = -1.0
    best_metrics = None
    best_state = deepcopy(model.state_dict())
    best_ep = 0
    no_imp = 0
    history = []

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(tr))
        sr = sm = sq = sc = 0.0
        nb = 0
        for i0 in range(0, len(tr), batch_size):
            batch = [tr[int(k)] for k in order[i0 : i0 + batch_size]]
            xb, pmask, rb, mb, qb, cb = pad_batch_v4(batch, "v3" if is_v3 else feature_mode, device, augment_shift=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                if is_v3:
                    r_log, c24_log, chg_log = model(xb)
                    q_log = None
                else:
                    out = model(xb, key_padding_mask=pmask)
                    r_log, q_log, c24_log, chg_log = out["root_logits"], out["qual_logits"], out["chord24_logits"], out["change_logits"]

                r_cnt = (rb >= 0).sum().clamp_min(1)
                m_cnt = (mb >= 0).sum().clamp_min(1)
                loss_root = F.cross_entropy(r_log.flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=label_smoothing, reduction="sum") / r_cnt
                loss_mm = F.cross_entropy(c24_log.flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=label_smoothing, reduction="sum") / m_cnt

                loss_qual = torch.tensor(0.0, device=device)
                if qual_cond_loss_w > 0.0 and q_log is not None:
                    q_mask = (rb >= 0) & (qb >= 0)
                    if q_mask.any():
                        gold_r_idx = rb[q_mask]
                        q_sel = q_log[q_mask]  # [N, 12, 2]
                        q_at_gold = q_sel[torch.arange(len(gold_r_idx), device=device), gold_r_idx]  # [N, 2]
                        loss_qual = F.cross_entropy(q_at_gold, qb[q_mask], label_smoothing=label_smoothing)

                c_mask = cb >= 0.0
                if c_mask.any():
                    loss_chg = F.binary_cross_entropy_with_logits(chg_log[c_mask], cb[c_mask], pos_weight=pos_w)
                else:
                    loss_chg = torch.tensor(0.0, device=device)

                loss = root_loss_w * loss_root + 1.0 * loss_mm + qual_cond_loss_w * loss_qual + change_loss_w * loss_chg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            sr += float(loss_root.item()); sm += float(loss_mm.item())
            sq += float(loss_qual.item()); sc += float(loss_chg.item())
            nb += 1
        sched.step()

        # Validate every epoch (fast: <0.15s!)
        lp24, pchg = infer_songs_v4(model, val_songs, feature_mode, device, is_v3=is_v3)
        ev = eval_val_detailed(val_songs, [chord24_to_36(lp.argmax(-1)) for lp in lp24], pchg)
        history.append({
            "epoch": ep,
            "tr_root": round(sr / max(1, nb), 4),
            "tr_mm": round(sm / max(1, nb), 4),
            "tr_qual": round(sq / max(1, nb), 4),
            "tr_chg": round(sc / max(1, nb), 4),
            "val_root": ev["root_macro"],
            "val_mm": ev["mm_macro"],
            "val_chg_f1": ev["exact_chg_f1"],
            "val_bh_f1": ev.get("boundary_head_f1_05"),
        })
        if ev["mm_macro"] > best_mm + 1e-4:
            best_mm = ev["mm_macro"]
            best_metrics = ev
            best_state = deepcopy(model.state_dict())
            best_ep = ep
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

    ckpt_path = None
    ckpt_sha = None
    if save_ckpt:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = CKPT_DIR / f"{run_name}_seed{seed}.pt"
        if is_v3:
            save_lead_harmony_checkpoint(ckpt_path, model, decoder=None, meta={"run": run_name, "seed": seed, "val": best_metrics})
        else:
            n_pc, n_sc = mode_dims(feature_mode)
            save_v4_checkpoint(
                ckpt_path, model, arch=arch, feature_mode=feature_mode,
                arch_kwargs={"n_pc_blocks": n_pc, "n_scalars": n_sc, **arch_kwargs},
                rerank_cfg=None,
                meta={"run": run_name, "seed": seed, "val": best_metrics},
            )
        ckpt_sha = sha256_file(ckpt_path)

    rec = {
        "run_name": run_name,
        "arch": arch,
        "feature_mode": feature_mode,
        "arch_kwargs": arch_kwargs,
        "seed": seed,
        "params": n_params,
        "train_songs": len(tr),
        "epochs_max": epochs,
        "epochs_run": len(history),
        "best_epoch": best_ep,
        "batch_size": batch_size,
        "lr": lr,
        "root_loss_w": root_loss_w,
        "qual_cond_loss_w": qual_cond_loss_w,
        "change_loss_w": change_loss_w,
        "elapsed_s": elapsed,
        "sec_per_epoch": round(elapsed / max(1, len(history)), 3),
        "peak_vram_mb": peak_vram,
        "val_metrics": best_metrics,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "checkpoint_sha256": ckpt_sha,
        "history_tail": history[-5:],
    }
    print(
        f"[{run_name:28s} s={seed}] params={n_params:7d} ep={best_ep:2d}/{len(history):2d} "
        f"val_root={best_metrics['root_macro']:.4f} val_mm={best_metrics['mm_macro']:.4f} "
        f"({best_metrics['mm_correct_over_valid']}) chgF1={best_metrics['exact_chg_f1']:.4f} "
        f"FA={best_metrics['false_alarms']} Miss={best_metrics['missed_changes']} "
        f"bhF1={best_metrics.get('boundary_head_f1_05')} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return model, rec


def save_experiment_logs(records: list[dict], boundary_ablation: list[dict], extra: dict | None = None) -> None:
    payload = {"runs": records, "direction_b_rerank_val_ablation": boundary_ablation, **(extra or {})}
    EXP_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with EXP_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "run_name", "arch", "feature_mode", "seed", "params", "best_ep", "epochs_run",
            "val_root_macro", "val_mm_macro", "val_mm_micro", "exact_chg_f1", "tol1_chg_f1",
            "false_alarms", "missed_changes", "boundary_head_f1", "elapsed_s", "peak_vram_mb", "ckpt_sha12",
        ])
        for r in records:
            m = r["val_metrics"]
            w.writerow([
                r["run_name"], r["arch"], r["feature_mode"], r["seed"], r["params"], r["best_epoch"], r["epochs_run"],
                m["root_macro"], m["mm_macro"], m["mm_micro"], m["exact_chg_f1"], m["tol1_chg_f1"],
                m["false_alarms"], m["missed_changes"], m.get("boundary_head_f1_05"),
                r["elapsed_s"], r["peak_vram_mb"], (r["checkpoint_sha256"] or "")[:12],
            ])


def sweep_boundary_reranker_val(
    tag: str,
    val_songs: list[dict],
    lp24_list: list[np.ndarray],
    pchg_list: list[np.ndarray],
    baseline_metrics: dict,
) -> tuple[dict, list[dict]]:
    """Sweep Direction B close-margin boundary reranker strictly on VAL, tracking mm_macro, exact_chg_f1, FA, Missed."""
    grid = [
        {"margin_thr": 0.45, "stay_thr": 0.25, "chg_thr": 0.75, "stay_boost": 0.30, "chg_boost": 0.30},
        {"margin_thr": 0.65, "stay_thr": 0.30, "chg_thr": 0.70, "stay_boost": 0.40, "chg_boost": 0.40},
        {"margin_thr": 0.85, "stay_thr": 0.35, "chg_thr": 0.65, "stay_boost": 0.55, "chg_boost": 0.55},
        {"margin_thr": 0.65, "stay_thr": 0.20, "chg_thr": 0.60, "stay_boost": 0.25, "chg_boost": 0.55},  # rescue missed focus
        {"margin_thr": 0.65, "stay_thr": 0.35, "chg_thr": 0.85, "stay_boost": 0.45, "chg_boost": 0.20},  # suppress FA focus
    ]
    rows = []
    for cfg in grid:
        preds = [chord24_to_36(boundary_guided_rerank(lp, pc, **cfg)) for lp, pc in zip(lp24_list, pchg_list)]
        ev = eval_val_detailed(val_songs, preds, pchg_list)
        rows.append({"tag": tag, "cfg": cfg, "metrics": ev})
        print(
            f"  [DirB {tag}] m={cfg['margin_thr']} st={cfg['stay_thr']}/{cfg['stay_boost']} ch={cfg['chg_thr']}/{cfg['chg_boost']} -> "
            f"mm={ev['mm_macro']:.4f} (Δ{ev['mm_macro']-baseline_metrics['mm_macro']:+.4f}) "
            f"chgF1={ev['exact_chg_f1']:.4f} (Δ{ev['exact_chg_f1']-baseline_metrics['exact_chg_f1']:+.4f}) "
            f"FA={ev['false_alarms']} ({ev['false_alarms']-baseline_metrics['false_alarms']:+d}) "
            f"Miss={ev['missed_changes']} ({ev['missed_changes']-baseline_metrics['missed_changes']:+d})",
            flush=True,
        )
    # Require non-regressing exact_chg_f1 (>= baseline - 0.003) when selecting best rerank point
    elig = [r for r in rows if r["metrics"]["exact_chg_f1"] >= baseline_metrics["exact_chg_f1"] - 0.003]
    best = max(elig or rows, key=lambda r: (r["metrics"]["mm_macro"], r["metrics"]["exact_chg_f1"]))
    return best, rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    full = load_or_build_v4_cache()
    tr_songs, val_songs = full["train"], full["val"]  # STRICTLY train & val ONLY!
    print(f"Cached v4 melody features: train={len(tr_songs)}, val={len(val_songs)} (feats_v4 dim={tr_songs[0]['feats_v4'].shape[-1]})", flush=True)

    # Verify exact C12 equivariance of EquivariantLeadHarmonyNet on a random melody before training
    n_pc_wf, n_sc_wf = mode_dims("wide_fine")
    eq_test_m = EquivariantLeadHarmonyNet(n_pc_wf, n_sc_wf, d_root=32, num_gru_layers=1, num_attn_layers=1, dropout=0.0).eval()
    x0 = torch.from_numpy(slice_feature_mode(val_songs[0]["feats_v4"][:16], "wide_fine")).unsqueeze(0)
    x5 = transpose_mode_features(x0, 5, n_pc_wf)
    with torch.inference_mode():
        o0, o5 = eq_test_m(x0), eq_test_m(x5)
        eq_err_r = float((o0["root_logits"].roll(5, dims=-1) - o5["root_logits"]).abs().max().item())
        eq_err_c = float((o0["change_logits"] - o5["change_logits"]).abs().max().item())
    print(f"[Equivariance Sanity Check (+5 semitones)] root_diff={eq_err_r:.2e} boundary_diff={eq_err_c:.2e}", flush=True)
    assert eq_err_r < 1e-4 and eq_err_c < 1e-4

    records: list[dict] = []
    boundary_rows: list[dict] = []

    # =========================================================================
    # 0. CUDA SMOKE TESTS (64 songs, 2 epochs)
    # =========================================================================
    print("\n--- 0. CUDA SMOKE TESTS ---", flush=True)
    _, rec_sm_h = run_training_experiment(
        "smoke_hybrid_wide_fine", "hybrid", "wide_fine",
        {"hidden": 192, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.25},
        tr_songs, val_songs, device, seed=42, epochs=2, batch_size=16, max_songs=64, save_ckpt=False,
    )
    records.append(rec_sm_h)
    _, rec_sm_e = run_training_experiment(
        "smoke_equiv_wide_fine", "equivariant", "wide_fine",
        {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.25},
        tr_songs, val_songs, device, seed=42, epochs=2, batch_size=12, max_songs=64, save_ckpt=False,
    )
    records.append(rec_sm_e)
    save_experiment_logs(records, boundary_rows)

    # =========================================================================
    # 1. DIRECTION A SHORT PILOTS (35 epochs, seed=42 — isolate every change!)
    # =========================================================================
    print("\n--- 1. DIRECTION A PILOTS (Control -> Wider Context -> Fine Melody -> Decoupled Loss -> C12 Equivariant) ---", flush=True)

    # Control: v3 reproduced in-harness
    m_ctrl, rec_ctrl = run_training_experiment(
        "ctrl_v3_s42", "v3_ctrl", "v3",
        {"hidden": 192, "num_layers": 2, "dropout": 0.25},
        tr_songs, val_songs, device, seed=42, epochs=40, batch_size=24, lr=1.5e-3, weight_decay=1e-2,
    )
    records.append(rec_ctrl); save_experiment_logs(records, boundary_rows)

    # A1: Wider melody context ONLY (wide_ctx 108 dims + Full-Song Self-Attention)
    m_a1, rec_a1 = run_training_experiment(
        "A1_hybrid_wide_ctx", "hybrid", "wide_ctx",
        {"hidden": 192, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.25, "decoupled_heads": False},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=24, lr=1.2e-3,
    )
    records.append(rec_a1); save_experiment_logs(records, boundary_rows)

    # A2: Wider context + Fine melody cues (beat-1 anchor, lookahead, repeat, modulation, contour/register, phrase boundaries)
    m_a2, rec_a2 = run_training_experiment(
        "A2_hybrid_wide_fine", "hybrid", "wide_fine",
        {"hidden": 192, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.25, "decoupled_heads": False},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=24, lr=1.2e-3,
    )
    records.append(rec_a2); save_experiment_logs(records, boundary_rows)

    # A3: Separate Root & Conditional Maj/Min Loss + Decoupled Factorized Heads (on winning hybrid features)
    best_hyb_fmode = "wide_fine" if rec_a2["val_metrics"]["mm_macro"] >= rec_a1["val_metrics"]["mm_macro"] else "wide_ctx"
    m_a3, rec_a3 = run_training_experiment(
        "A3_hybrid_decoupled_loss", "hybrid", best_hyb_fmode,
        {"hidden": 192, "num_gru_layers": 2, "num_attn_layers": 2, "n_heads": 4, "dropout": 0.25, "decoupled_heads": True},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=24, lr=1.2e-3,
        root_loss_w=0.80, qual_cond_loss_w=0.60,
    )
    records.append(rec_a3); save_experiment_logs(records, boundary_rows)

    # A4: True C12-Equivariant contextual network on wide_ctx (108 dims)
    m_a4, rec_a4 = run_training_experiment(
        "A4_equiv_wide_ctx", "equivariant", "wide_ctx",
        {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.25, "decoupled_heads": False},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=16, lr=1.2e-3,
    )
    records.append(rec_a4); save_experiment_logs(records, boundary_rows)

    # A5: True C12-Equivariant contextual network on wide_fine (156 dims)
    m_a5, rec_a5 = run_training_experiment(
        "A5_equiv_wide_fine", "equivariant", "wide_fine",
        {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.25, "decoupled_heads": False},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=16, lr=1.2e-3,
    )
    records.append(rec_a5); save_experiment_logs(records, boundary_rows)

    # A6: True C12-Equivariant with decoupled Root + Conditional Maj/Min loss (on winning equiv features)
    best_eq_fmode = "wide_fine" if rec_a5["val_metrics"]["mm_macro"] >= rec_a4["val_metrics"]["mm_macro"] else "wide_ctx"
    m_a6, rec_a6 = run_training_experiment(
        "A6_equiv_decoupled_loss", "equivariant", best_eq_fmode,
        {"d_root": 64, "num_gru_layers": 2, "num_attn_layers": 1, "n_heads": 4, "dropout": 0.25, "decoupled_heads": True},
        tr_songs, val_songs, device, seed=42, epochs=35, batch_size=16, lr=1.2e-3,
        root_loss_w=0.80, qual_cond_loss_w=0.60,
    )
    records.append(rec_a6); save_experiment_logs(records, boundary_rows)

    # Pick top Direction A pilot on VAL
    dir_a_pilots = [
        (m_a1, rec_a1), (m_a2, rec_a2), (m_a3, rec_a3),
        (m_a4, rec_a4), (m_a5, rec_a5), (m_a6, rec_a6),
    ]
    top_a_model, top_a_rec = max(dir_a_pilots, key=lambda pair: pair[1]["val_metrics"]["mm_macro"])
    print(f"\n--> Best Direction A short pilot on VAL: {top_a_rec['run_name']} (mm={top_a_rec['val_metrics']['mm_macro']}, chgF1={top_a_rec['val_metrics']['exact_chg_f1']})", flush=True)

    # =========================================================================
    # 2. DIRECTION B — BOUNDARY HEAD & CLOSE-MARGIN RERANKING (VAL ONLY)
    # =========================================================================
    print("\n--- 2. DIRECTION B: CHORD-CHANGE BOUNDARY TIMING & CLOSE-MARGIN RERANKING ---", flush=True)

    # B1: Train stronger boundary-weighted variant on the winning Direction A architecture
    m_b1, rec_b1 = run_training_experiment(
        "B1_boundary_weighted", top_a_rec["arch"], top_a_rec["feature_mode"],
        top_a_rec["arch_kwargs"],
        tr_songs, val_songs, device, seed=42, epochs=35,
        batch_size=top_a_rec["batch_size"], lr=top_a_rec["lr"],
        root_loss_w=top_a_rec["root_loss_w"], qual_cond_loss_w=top_a_rec["qual_cond_loss_w"],
        change_loss_w=0.65,
    )
    records.append(rec_b1); save_experiment_logs(records, boundary_rows)

    # Evaluate Direction B reranker on (i) ctrl_v3, (ii) top Direction A pilot, and (iii) B1 boundary-weighted pilot
    lp_ctrl, pc_ctrl = infer_songs_v4(m_ctrl, val_songs, "v3", device, is_v3=True)
    lp_topa, pc_topa = infer_songs_v4(top_a_model, val_songs, top_a_rec["feature_mode"], device)
    lp_b1, pc_b1 = infer_songs_v4(m_b1, val_songs, rec_b1["feature_mode"], device)

    # Test Direction B standalone on ctrl_v3 (both v3's own boundary head AND B1's dedicated boundary head!)
    best_b_on_ctrl_own, rows_c1 = sweep_boundary_reranker_val("ctrl_v3+own_bh", val_songs, lp_ctrl, pc_ctrl, rec_ctrl["val_metrics"])
    best_b_on_ctrl_b1, rows_c2 = sweep_boundary_reranker_val("ctrl_v3+B1_bh", val_songs, lp_ctrl, pc_b1, rec_ctrl["val_metrics"])
    best_b_on_topa, rows_a = sweep_boundary_reranker_val("topA+own_bh", val_songs, lp_topa, pc_topa, top_a_rec["val_metrics"])
    best_b_on_b1, rows_b1 = sweep_boundary_reranker_val("B1+B1_bh", val_songs, lp_b1, pc_b1, rec_b1["val_metrics"])
    boundary_rows.extend(rows_c1 + rows_c2 + rows_a + rows_b1)
    save_experiment_logs(records, boundary_rows)

    # =========================================================================
    # 3. EXTENDED TRAINING (UP TO 65 EPOCHS, PATIENCE 12) ON TOP 2 WINNERS
    # =========================================================================
    print("\n--- 3. EXTENDED TRAINING ON TOP 2 DIRECTION-A CONFIGS ---", flush=True)
    # Sort distinct archs or top 2 pilots on VAL
    sorted_pilots = sorted(dir_a_pilots, key=lambda pair: pair[1]["val_metrics"]["mm_macro"], reverse=True)
    ext_targets = [sorted_pilots[0][1]]
    for _, r in sorted_pilots[1:]:
        if r["arch"] != ext_targets[0]["arch"] or r["feature_mode"] != ext_targets[0]["feature_mode"]:
            ext_targets.append(r)
            break

    ext_models = []
    for idx_e, base_r in enumerate(ext_targets):
        # Slightly richer capacity or lower LR cosine for extended run
        akw = dict(base_r["arch_kwargs"])
        if base_r["arch"] == "equivariant":
            akw = {**akw, "d_root": 80, "num_attn_layers": 2, "dropout": 0.28}
            bsz, lr_e = 14, 1.0e-3
        else:
            akw = {**akw, "hidden": 256, "num_attn_layers": 2, "dropout": 0.28}
            bsz, lr_e = 20, 1.0e-3
        m_ext, rec_ext = run_training_experiment(
            f"EXT{idx_e+1}_{base_r['arch']}_{base_r['feature_mode']}",
            base_r["arch"], base_r["feature_mode"], akw,
            tr_songs, val_songs, device, seed=42, epochs=65, batch_size=bsz, lr=lr_e,
            weight_decay=2.0e-2, root_loss_w=base_r["root_loss_w"],
            qual_cond_loss_w=base_r["qual_cond_loss_w"], change_loss_w=0.30, patience=12,
        )
        records.append(rec_ext)
        ext_models.append((m_ext, rec_ext))
        # Also test Direction B reranker on each extended model!
        lp_e, pc_e = infer_songs_v4(m_ext, val_songs, rec_ext["feature_mode"], device)
        _, rows_e = sweep_boundary_reranker_val(f"{rec_ext['run_name']}+bh", val_songs, lp_e, pc_e, rec_ext["val_metrics"])
        boundary_rows.extend(rows_e)
        save_experiment_logs(records, boundary_rows)

    print("\n=== STAGE 2 COMPLETE — TOP VAL RUNS ===", flush=True)
    for r in sorted([x for x in records if not x["run_name"].startswith("smoke_")], key=lambda x: x["val_metrics"]["mm_macro"], reverse=True)[:6]:
        m = r["val_metrics"]
        print(f"  {r['run_name']:32s} | root={m['root_macro']:.4f} mm={m['mm_macro']:.4f} ({m['mm_correct_over_valid']}) chgF1={m['exact_chg_f1']:.4f} FA={m['false_alarms']} Miss={m['missed_changes']} | {r['elapsed_s']}s {r['peak_vram_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
