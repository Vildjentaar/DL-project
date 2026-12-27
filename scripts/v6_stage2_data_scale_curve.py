"""Stage 2 (lead_harmony_v6): Nested Data-Scale Learning Curve (175 -> 350 -> 698 compositions) on RTX 5070.

STRICT RULES:
- Uses ONLY POP909 train (698 songs) and val (86 songs). 86 TEST songs are NEVER loaded or touched!
- Nested composition-group-disjoint subsets: S175 ⊂ S350 ⊂ S698 (data_seed=42, zero group splitting).
- Exact same compact model (CompactSparseContextNet, v5_full 260d, 77K params) across all scales.
- Fair pre-specified training budgets:
  1) PRIMARY (Step-Matched, 2 seeds: 42 & 101): 1,540 gradient steps for all three scales
     (175 -> 140 epochs, 350 -> 70 epochs, 698 -> 35 epochs), cosine LR over 1,540 steps,
     identical eval interval (every 44 steps = 35 eval checkpoints), identical early-stopping patience (12 evals = 528 steps).
  2) DIAGNOSTIC (Fixed-Epoch, seed=42): 35 epochs for 175 (385 steps) and 350 (770 steps) to show step-starvation vs step-matched cleanly.
"""

from __future__ import annotations

import csv
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony_v5 import CompactSparseContextNet, v5_mode_dims
from v5_stage2_solution_a_ablations import (
    V5_CACHE_PT,
    apply_contiguous_span_mask,
    infer_v5,
    pad_batch_v5,
)
from v6_stage1_top3_and_sparse_subtypes import V6_OUT, evaluate_top_k_and_slices

DATA_SEED = 42
SEEDS_STEP_MATCHED = (42, 101)
FEATURE_MODE = "v5_full"
ARCH_KWARGS = {"d_root": 44, "dropout": 0.28}


def build_nested_group_subsets(
    train_songs: list[dict],
    targets: tuple[int, ...] = (175, 350, 698),
    seed: int = DATA_SEED,
) -> dict[int, list[int]]:
    """Build exact nested composition-group-disjoint index subsets: S175 ⊂ S350 ⊂ S698."""
    by_grp: dict[str, list[int]] = {}
    for i, s in enumerate(train_songs):
        by_grp.setdefault(s["group_id"], []).append(i)
    grp_ids = sorted(by_grp.keys())
    rng = np.random.default_rng(seed)
    perm = [grp_ids[int(k)] for k in rng.permutation(len(grp_ids))]

    # Greedily select whole groups in permuted order; if a 2-song group would overshoot by 1, defer it by 1 position
    # so we hit exact target sizes (175, 350, 698) without EVER splitting a composition group!
    ordered_grps = list(perm)
    subsets: dict[int, list[int]] = {}
    used_grps: list[str] = []
    used_indices: list[int] = []
    remaining = list(ordered_grps)

    for tgt in targets:
        if tgt == len(train_songs):
            for g in remaining:
                used_grps.append(g)
                used_indices.extend(by_grp[g])
            remaining = []
        else:
            deferred = []
            idx_r = 0
            while len(used_indices) < tgt and idx_r < len(remaining):
                g = remaining[idx_r]
                idx_r += 1
                sz = len(by_grp[g])
                if len(used_indices) + sz <= tgt:
                    used_grps.append(g)
                    used_indices.extend(by_grp[g])
                else:
                    deferred.append(g)
            remaining = deferred + remaining[idx_r:]
        assert len(used_indices) == tgt, f"Expected {tgt}, got {len(used_indices)}"
        subsets[tgt] = sorted(used_indices)

    # Verify strict nesting and zero group splitting
    for a, b in zip(targets[:-1], targets[1:]):
        assert set(subsets[a]).issubset(set(subsets[b])), f"Not nested: {a} -> {b}"
        ga = {train_songs[i]["group_id"] for i in subsets[a]}
        gb_only = {train_songs[i]["group_id"] for i in set(subsets[b]) - set(subsets[a])}
        assert len(ga & gb_only) == 0, f"Group split between {a} and {b}"
    return subsets


def train_compact_step_budget(
    run_name: str,
    tr_songs: list[dict],
    val_songs: list[dict],
    device: torch.device,
    *,
    seed: int,
    total_steps: int,
    eval_every_steps: int,
    patience_evals: int,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    sparse_loss_w: float = 1.35,
    span_mask_p: float = 0.12,
    change_loss_w: float = 0.30,
    ema_decay: float = 0.985,
) -> dict:
    """Train CompactSparseContextNet under an exact pre-specified gradient-step budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_pc, n_sc = v5_mode_dims(FEATURE_MODE)
    model = CompactSparseContextNet(n_pc_blocks=n_pc, n_scalars=n_sc, **ARCH_KWARGS).to(device)
    ema_model = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in tr_songs)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in tr_songs)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    steps_per_epoch = math.ceil(len(tr_songs) / batch_size)
    max_epochs_equiv = round(total_steps / steps_per_epoch, 2)

    t0 = time.perf_counter()
    step = 0
    epoch = 0
    best_score = -1.0
    best_step = 0
    best_epoch = 0.0
    best_ema = False
    best_state = deepcopy(model.state_dict())
    no_imp = 0
    early_stopped = False

    while step < total_steps:
        epoch += 1
        model.train()
        order = np.random.permutation(len(tr_songs))
        for i0 in range(0, len(tr_songs), batch_size):
            if step >= total_steps:
                break
            batch = [tr_songs[int(k)] for k in order[i0 : i0 + batch_size]]
            xb, pmask, spmask, rb, mb, cb = pad_batch_v5(batch, FEATURE_MODE, device, augment_shift=True)
            xb = apply_contiguous_span_mask(xb, pmask, FEATURE_MODE, span_mask_p)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(xb, key_padding_mask=pmask)
                r_log, c24_log, chg_log = out["root_logits"], out["chord24_logits"], out["change_logits"]

                slot_w = torch.where(spmask, torch.full_like(cb, sparse_loss_w), torch.ones_like(cb))
                r_valid = (rb >= 0).float() * slot_w
                m_valid = (mb >= 0).float() * slot_w

                ce_r = F.cross_entropy(r_log.flatten(0, 1), rb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(rb)
                ce_m = F.cross_entropy(c24_log.flatten(0, 1), mb.flatten(), ignore_index=-100, label_smoothing=0.05, reduction="none").view_as(mb)
                loss_root = (ce_r * r_valid).sum() / r_valid.sum().clamp_min(1.0)
                loss_mm = (ce_m * m_valid).sum() / m_valid.sum().clamp_min(1.0)

                c_mask = cb >= 0.0
                loss_chg = (
                    F.binary_cross_entropy_with_logits(chg_log[c_mask], cb[c_mask], pos_weight=pos_w)
                    if c_mask.any()
                    else torch.tensor(0.0, device=device)
                )
                loss = 0.35 * loss_root + 0.65 * loss_mm + change_loss_w * loss_chg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1

            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            if step % eval_every_steps == 0 or step == total_steps:
                l_raw, p_raw = infer_v5(model, val_songs, FEATURE_MODE, device)
                l_ema, p_ema = infer_v5(ema_model, val_songs, FEATURE_MODE, device)
                ev_r = evaluate_top_k_and_slices(val_songs, l_raw, p_raw)
                ev_e = evaluate_top_k_and_slices(val_songs, l_ema, p_ema)
                sc_r = ev_r["raw"]["mm_macro"]
                sc_e = ev_e["raw"]["mm_macro"]
                use_ema = sc_e >= sc_r
                sc = sc_e if use_ema else sc_r
                if sc > best_score + 1e-4:
                    best_score = sc
                    best_step = step
                    best_epoch = round(step / steps_per_epoch, 2)
                    best_ema = use_ema
                    best_state = deepcopy((ema_model if use_ema else model).state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience_evals:
                        early_stopped = True
                        break
        if early_stopped:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram = 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    model.load_state_dict(best_state)
    model.eval()
    l_best, p_best = infer_v5(model, val_songs, FEATURE_MODE, device)
    final_eval = evaluate_top_k_and_slices(val_songs, l_best, p_best)

    n_valid_tr = sum(int((s["majmin"] >= 0).sum()) for s in tr_songs)
    rec = {
        "run_name": run_name,
        "n_songs": len(tr_songs),
        "n_groups": len({s["group_id"] for s in tr_songs}),
        "n_valid_train_slots": n_valid_tr,
        "seed": seed,
        "data_seed": DATA_SEED,
        "params": n_params,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "budget_total_steps": total_steps,
        "budget_max_epochs_equiv": max_epochs_equiv,
        "eval_every_steps": eval_every_steps,
        "patience_evals": patience_evals,
        "steps_run": step,
        "epochs_run": round(step / steps_per_epoch, 2),
        "best_step": best_step,
        "best_epoch": best_epoch,
        "best_ema": best_ema,
        "early_stopped": early_stopped,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram,
        "val_eval": final_eval,
    }
    s_all = final_eval["slices"]["all"]
    s_sp = final_eval["slices"]["sparse"]
    print(
        f"[{run_name:28s}] N={len(tr_songs):3d} sd={seed:3d} | steps={step:4d}/{total_steps} (best@{best_step:4d}/ep{best_epoch:5.1f}, es={str(early_stopped):5s}) | "
        f"mm={final_eval['raw']['mm_macro']:.4f}(+B {final_eval['dirb']['mm_macro']:.4f}) t3={s_all['top3_micro']:.4f} "
        f"sp={s_sp['top1_micro']:.4f} chgF1={final_eval['dirb']['exact_chg_f1']:.4f} FA/M={final_eval['dirb']['false_alarms']}/{final_eval['dirb']['missed_changes']} "
        f"NLL={final_eval['calibration']['nll']:.4f} ECE={final_eval['calibration']['ece']:.4f} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return rec


def main() -> int:
    t0 = time.perf_counter()
    V6_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6 Stage 2] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs = cache["train"]
    val_songs = cache["val"]
    del cache  # NEVER touch test!

    subsets = build_nested_group_subsets(train_songs, targets=(175, 350, 698), seed=DATA_SEED)
    s175_set, s350_set = set(subsets[175]), set(subsets[350])

    # Verify zero overlap with VAL
    val_grps = {s["group_id"] for s in val_songs}
    tr_grps = {s["group_id"] for s in train_songs}
    assert len(val_grps & tr_grps) == 0

    # Save nested subset manifest CSV
    manifest_path = V6_OUT / "nested_data_subsets_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_idx", "piece_id", "group_id", "n_slots", "n_valid_mm_slots", "in_175", "in_350", "in_698", "data_seed"])
        for i, s in enumerate(train_songs):
            w.writerow([
                i, s["piece_id"], s["group_id"], s["n_slots"], int((s["majmin"] >= 0).sum()),
                int(i in s175_set), int(i in s350_set), 1, DATA_SEED,
            ])

    # Primary: Step-matched budget (1,540 gradient steps = 35 epochs @ N=698, eval every 44 steps, patience=12 evals)
    # across 2 seeds (42, 101) for N=175, 350, 698
    records = []
    for n_sz in (175, 350, 698):
        sub_tr = [train_songs[i] for i in subsets[n_sz]]
        for sd in SEEDS_STEP_MATCHED:
            rec = train_compact_step_budget(
                f"step1540_N{n_sz}_s{sd}",
                sub_tr,
                val_songs,
                device,
                seed=sd,
                total_steps=1540,
                eval_every_steps=44,
                patience_evals=12,
            )
            rec["budget_mode"] = "step_matched_1540"
            records.append(rec)

    # Diagnostic: Fixed-epoch budget (35 epochs, seed=42) for N=175 (385 steps) and N=350 (770 steps)
    for n_sz, ep_steps in ((175, 35 * 11), (350, 35 * 22)):
        sub_tr = [train_songs[i] for i in subsets[n_sz]]
        rec = train_compact_step_budget(
            f"fixed35ep_N{n_sz}_s42",
            sub_tr,
            val_songs,
            device,
            seed=42,
            total_steps=ep_steps,
            eval_every_steps=math.ceil(n_sz / 16),
            patience_evals=12,
        )
        rec["budget_mode"] = "fixed_35_epochs"
        records.append(rec)

    # Aggregate step-matched summary by scale
    summary_by_scale = {}
    for n_sz in (175, 350, 698):
        runs = [r for r in records if r["budget_mode"] == "step_matched_1540" and r["n_songs"] == n_sz]
        mm_raw = [r["val_eval"]["raw"]["mm_macro"] for r in runs]
        mm_dirb = [r["val_eval"]["dirb"]["mm_macro"] for r in runs]
        t3 = [r["val_eval"]["slices"]["all"]["top3_micro"] for r in runs]
        sp = [r["val_eval"]["slices"]["sparse"]["top1_micro"] for r in runs]
        sp_emp = [r["val_eval"]["slices"]["sparse_empty_slot"]["top1_micro"] for r in runs]
        dn = [r["val_eval"]["slices"]["dense"]["top1_micro"] for r in runs]
        chg = [r["val_eval"]["dirb"]["exact_chg_f1"] for r in runs]
        nll = [r["val_eval"]["calibration"]["nll"] for r in runs]
        summary_by_scale[str(n_sz)] = {
            "n_songs": n_sz,
            "n_groups": runs[0]["n_groups"],
            "n_valid_train_slots": runs[0]["n_valid_train_slots"],
            "seeds": list(SEEDS_STEP_MATCHED),
            "mm_macro_raw_mean": round(float(np.mean(mm_raw)), 4),
            "mm_macro_raw_std": round(float(np.std(mm_raw)), 4),
            "mm_macro_dirb_mean": round(float(np.mean(mm_dirb)), 4),
            "mm_macro_dirb_std": round(float(np.std(mm_dirb)), 4),
            "top3_micro_mean": round(float(np.mean(t3)), 4),
            "sparse_top1_mean": round(float(np.mean(sp)), 4),
            "sparse_empty_top1_mean": round(float(np.mean(sp_emp)), 4),
            "dense_top1_mean": round(float(np.mean(dn)), 4),
            "exact_chg_f1_mean": round(float(np.mean(chg)), 4),
            "nll_mean": round(float(np.mean(nll)), 4),
        }

    # Slopes per doubling
    s175 = summary_by_scale["175"]
    s350 = summary_by_scale["350"]
    s698 = summary_by_scale["698"]
    slopes = {
        "delta_175_to_350_mm_dirb": round(s350["mm_macro_dirb_mean"] - s175["mm_macro_dirb_mean"], 4),
        "delta_350_to_698_mm_dirb": round(s698["mm_macro_dirb_mean"] - s350["mm_macro_dirb_mean"], 4),
        "delta_175_to_350_top3": round(s350["top3_micro_mean"] - s175["top3_micro_mean"], 4),
        "delta_350_to_698_top3": round(s698["top3_micro_mean"] - s350["top3_micro_mean"], 4),
        "delta_175_to_350_sparse": round(s350["sparse_top1_mean"] - s175["sparse_top1_mean"], 4),
        "delta_350_to_698_sparse": round(s698["sparse_top1_mean"] - s350["sparse_top1_mean"], 4),
        "delta_175_to_350_nll": round(s350["nll_mean"] - s175["nll_mean"], 4),
        "delta_350_to_698_nll": round(s698["nll_mean"] - s350["nll_mean"], 4),
    }

    # Save CSV
    csv_path = V6_OUT / "data_scale_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "run_name", "budget_mode", "n_songs", "n_groups", "n_valid_train_slots", "seed", "data_seed",
            "budget_total_steps", "steps_run", "epochs_run", "best_step", "best_epoch", "early_stopped",
            "val_mm_macro_raw", "val_mm_macro_dirb", "val_mm_micro", "val_top2", "val_top3",
            "val_sparse_t1", "val_sparse_empty_t1", "val_sparse_carry_t1", "val_sparse_few_t1", "val_dense_t1",
            "val_exact_chg_f1", "val_fa", "val_missed", "val_nll", "val_ece", "elapsed_s", "peak_vram_mb",
        ])
        for r in records:
            ev = r["val_eval"]
            sl = ev["slices"]
            w.writerow([
                r["run_name"], r["budget_mode"], r["n_songs"], r["n_groups"], r["n_valid_train_slots"], r["seed"], r["data_seed"],
                r["budget_total_steps"], r["steps_run"], r["epochs_run"], r["best_step"], r["best_epoch"], r["early_stopped"],
                ev["raw"]["mm_macro"], ev["dirb"]["mm_macro"], ev["raw"]["mm_micro"], sl["all"]["top2_micro"], sl["all"]["top3_micro"],
                sl["sparse"]["top1_micro"], sl["sparse_empty_slot"]["top1_micro"], sl["sparse_carryover_only"]["top1_micro"],
                sl["sparse_few_new_attacks"]["top1_micro"], sl["dense"]["top1_micro"],
                ev["dirb"]["exact_chg_f1"], ev["dirb"]["false_alarms"], ev["dirb"]["missed_changes"],
                ev["calibration"]["nll"], ev["calibration"]["ece"], r["elapsed_s"], r["peak_vram_mb"],
            ])

    out_json = {
        "stage": "V6_stage2_data_scale_curve",
        "model": {"arch": "CompactSparseContextNet", "feature_mode": FEATURE_MODE, "arch_kwargs": ARCH_KWARGS},
        "data_seed": DATA_SEED,
        "test_untouched": True,
        "manifest_csv": str(manifest_path),
        "summary_step_matched_by_scale": summary_by_scale,
        "doubling_slopes_step_matched": slopes,
        "runs": records,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    json_path = V6_OUT / "data_scale_curve.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Append Stage 2 summary to STATUS.md
    status_path = V6_OUT / "STATUS.md"
    prev = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    append_md = f"""
## Aşama 2 Özeti — İç İçe Veri Ölçeği Eğrisi (`175 → 350 → 698`, `CompactSparseContextNet` 77K, `data_seed=42`, `VAL`)
- **Adım-eşleşmeli adil bütçe (`1.540` gradyan adımı, her 44 adımda eval, `patience=12`, 2 seed `42/101`):**
  - `N=175`: `mm_macro (+B) = {s175['mm_macro_dirb_mean']:.4f} ± {s175['mm_macro_dirb_std']:.4f}`, `top-3 = {s175['top3_micro_mean']:.4f}`, `sparse = {s175['sparse_top1_mean']:.4f}`, `chgF1 = {s175['exact_chg_f1_mean']:.4f}`, `NLL = {s175['nll_mean']:.4f}`
  - `N=350`: `mm_macro (+B) = {s350['mm_macro_dirb_mean']:.4f} ± {s350['mm_macro_dirb_std']:.4f}`, `top-3 = {s350['top3_micro_mean']:.4f}`, `sparse = {s350['sparse_top1_mean']:.4f}`, `chgF1 = {s350['exact_chg_f1_mean']:.4f}`, `NLL = {s350['nll_mean']:.4f}`
  - `N=698`: `mm_macro (+B) = {s698['mm_macro_dirb_mean']:.4f} ± {s698['mm_macro_dirb_std']:.4f}`, `top-3 = {s698['top3_micro_mean']:.4f}`, `sparse = {s698['sparse_top1_mean']:.4f}`, `chgF1 = {s698['exact_chg_f1_mean']:.4f}`, `NLL = {s698['nll_mean']:.4f}`
- **İkiye katlama eğimi:** `175→350`: `Δmm = {slopes['delta_175_to_350_mm_dirb']:+.4f}` (`Δtop3 = {slopes['delta_175_to_350_top3']:+.4f}`, `ΔNLL = {slopes['delta_175_to_350_nll']:+.4f}`); `350→698`: `Δmm = {slopes['delta_350_to_698_mm_dirb']:+.4f}` (`Δtop3 = {slopes['delta_350_to_698_top3']:+.4f}`, `ΔNLL = {slopes['delta_350_to_698_nll']:+.4f}`).
- **Toplam Aşama 2 GPU süresi:** `{out_json['total_elapsed_s']}s`.
"""
    status_path.write_text(prev + append_md, encoding="utf-8")
    print(f"[V6 Stage 2] Saved {json_path} and {csv_path} in {out_json['total_elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
