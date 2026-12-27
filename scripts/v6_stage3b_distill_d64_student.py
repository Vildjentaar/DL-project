"""Stage 3B (lead_harmony_v6): Apply the LOCKED Stage 3A OOF-KD config (alpha=0.45, T=1.5, chg_kd_w=0.30)
to the V4-size-matched single student (EquivariantLeadHarmonyV5Net d_root=64, 269,956 params — ~6x smaller than
the 6-model V5 ensemble, same single-model class as V4's 256K), comparing 3 seeds (42, 101, 202) directly against:
  - Exact same d_root=64 architecture trained Gold-Only (V5B 3-seed checkpoints from V5),
  - Compact d_root=48 156K Gold-Only & OOF-KD students from Stage 3A,
  - V4 locked control (256K) and V5 6-model + Refiner research comparison.

ZERO hyperparameter tuning here (config strictly locked from Stage 3A VAL_DEV).
86 POP909 TEST songs remain 100% CLOSED and UNTOUCHED.
"""

from __future__ import annotations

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
    EquivariantLeadHarmonyV5Net,
    load_v5_checkpoint,
    save_v5_checkpoint,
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
    CKPT_DIR as V5_CKPT_DIR,
    V5_CACHE_PT,
    apply_contiguous_span_mask,
    infer_v5,
)
from v5_stage3_solution_b_and_multiseed import SEEDS, normalize_logp, paired_song_bootstrap
from v6_stage1_top3_and_sparse_subtypes import V6_OUT, evaluate_top_k_and_slices
from v6_stage3_oof_distillation import (
    OOF_CACHE_PT,
    STUDENT_FEATURE_MODE,
    V6_CKPT_DIR,
    agg_3seed,
    pad_batch_student,
)

D64_ARCH_KWARGS = {
    "d_root": 64,
    "num_gru_layers": 2,
    "num_attn_layers": 1,
    "n_heads": 4,
    "dropout": 0.32,
}


def train_d64_kd_seed(
    run_name: str,
    train_songs: list[dict],
    val_songs: list[dict],
    dev_set: set[str],
    hold_set: set[str],
    oof_lp24: list[np.ndarray],
    oof_pchg: list[np.ndarray],
    device: torch.device,
    *,
    seed: int,
    alpha_kd: float = 0.45,
    kd_temp: float = 1.5,
    chg_kd_w: float = 0.30,
    epochs: int = 42,
    batch_size: int = 16,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    sparse_loss_w: float = 1.35,
    span_mask_p: float = 0.12,
    change_loss_w: float = 0.30,
    ema_decay: float = 0.985,
    patience: int = 12,
) -> tuple[dict, list[np.ndarray], list[np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_pc, n_sc = v5_mode_dims(STUDENT_FEATURE_MODE)
    full_kw = {"n_pc_blocks": n_pc, "n_scalars": n_sc, **D64_ARCH_KWARGS}
    model = EquivariantLeadHarmonyV5Net(**full_kw).to(device)
    ema_model = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in train_songs)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in train_songs)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    dev_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in dev_set]
    hold_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in hold_set]
    val_dev_songs = [val_songs[i] for i in dev_idx]
    val_hold_songs = [val_songs[i] for i in hold_idx]

    t0 = time.perf_counter()
    best_sc, best_ep, best_ema, no_imp = -1.0, 0, False, 0
    best_state = deepcopy(model.state_dict())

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
                loss_gold = 0.35 * ((ce_r * rv).sum() / rv.sum().clamp_min(1.0)) + 0.65 * ((ce_m * mv).sum() / mv.sum().clamp_min(1.0))

                kd_w = (~pm).float() * sw
                p_teach_T = F.softmax(tlp / kd_temp, dim=-1)
                logp_stud_T = F.log_softmax(c24_log / kd_temp, dim=-1)
                kl_c24 = (F.kl_div(logp_stud_T, p_teach_T, reduction="none").sum(dim=-1) * (kd_temp * kd_temp) * kd_w).sum() / kd_w.sum().clamp_min(1.0)
                p_teach_r = p_teach_T.view(p_teach_T.shape[0], p_teach_T.shape[1], 12, 2).sum(dim=-1)
                logp_stud_r = F.log_softmax(r_log / kd_temp, dim=-1)
                kl_r = (F.kl_div(logp_stud_r, p_teach_r, reduction="none").sum(dim=-1) * (kd_temp * kd_temp) * kd_w).sum() / kd_w.sum().clamp_min(1.0)
                loss_harm = (1.0 - alpha_kd) * loss_gold + alpha_kd * (0.25 * kl_r + 0.75 * kl_c24)

                cm = cb >= 0.0
                if cm.any():
                    lc_g = F.binary_cross_entropy_with_logits(chg_log[cm], cb[cm], pos_weight=pos_w)
                    lc_s = F.binary_cross_entropy_with_logits(chg_log[cm], tpc[cm].clamp(1e-4, 1.0 - 1e-4))
                    loss_chg = (1.0 - chg_kd_w) * lc_g + chg_kd_w * lc_s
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

        if ep >= 8:
            l_r, _ = infer_v5(model, val_dev_songs, STUDENT_FEATURE_MODE, device)
            l_e, _ = infer_v5(ema_model, val_dev_songs, STUDENT_FEATURE_MODE, device)
            ev_r = eval_val_detailed(val_dev_songs, [chord24_to_36(lg.argmax(-1)) for lg in l_r])
            ev_e = eval_val_detailed(val_dev_songs, [chord24_to_36(lg.argmax(-1)) for lg in l_e])
            use_e = ev_e["mm_macro"] >= ev_r["mm_macro"]
            sc = ev_e["mm_macro"] if use_e else ev_r["mm_macro"]
            if sc > best_sc + 1e-4:
                best_sc, best_ep, best_ema = sc, ep, use_e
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
        "ckpt_path": str(ckpt_path), "ckpt_sha256": ckpt_sha,
        "val_dev_mm_raw": ev_dev["raw"]["mm_macro"], "val_dev_mm_dirb": ev_dev["dirb"]["mm_macro"],
        "val_hold_mm_raw": ev_hold["raw"]["mm_macro"], "val_hold_mm_dirb": ev_hold["dirb"]["mm_macro"],
        "val_eval": ev_all,
    }
    s_all = ev_all["slices"]["all"]
    s_sp = ev_all["slices"]["sparse"]
    print(
        f"[{run_name:28s}] sd={seed:3d} | ep={best_ep:2d} | "
        f"VAL mm={ev_all['raw']['mm_macro']:.4f}(+B {ev_all['dirb']['mm_macro']:.4f}) "
        f"[dev={ev_dev['dirb']['mm_macro']:.4f}, hold={ev_hold['dirb']['mm_macro']:.4f}] | "
        f"t3={s_all['top3_micro']:.4f} sp={s_sp['top1_micro']:.4f} "
        f"chgF1={ev_all['dirb']['exact_chg_f1']:.4f} FA/M={ev_all['dirb']['false_alarms']}/{ev_all['dirb']['missed_changes']} "
        f"NLL={ev_all['calibration']['nll']:.4f} ECE={ev_all['calibration']['ece']:.4f} | {elapsed:.1f}s {peak_vram:.0f}MB",
        flush=True,
    )
    return rec, lp_val, p_val


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert sha256_file(V4_CKPT) == EXPECTED_V4_SHA

    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs, val_songs = cache["train"], cache["val"]
    del cache  # TEST untouched!

    inner = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_set, hold_set = set(inner["val_dev_piece_ids"]), set(inner["val_hold_piece_ids"])
    dev_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in dev_set]
    hold_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in hold_set]
    val_dev_songs = [val_songs[i] for i in dev_idx]
    val_hold_songs = [val_songs[i] for i in hold_idx]

    oof_blob = torch.load(OOF_CACHE_PT, map_location="cpu", weights_only=False)
    oof_lp, oof_pc = oof_blob["oof_lp24"], oof_blob["oof_pchg"]

    # Reference 1: V4 locked control on VAL
    m_v4, b_v4 = load_v4_checkpoint(V4_CKPT)
    m_v4 = m_v4.to(device)
    v4_lg, v4_pc = raw_logits_and_pchg(m_v4, val_songs, b_v4["feature_mode"], device)
    v4_lp = normalize_logp(v4_lg)
    v4_p36 = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(v4_lp, v4_pc)]

    # Reference 2: Exact same d_root=64 architecture trained Gold-Only (V5B 3-seed checkpoints)
    v5b_gold_recs, v5b_gold_lps, v5b_gold_pcs = [], [], []
    for sd in SEEDS:
        m, b = load_v5_checkpoint(V5_CKPT_DIR / f"V5B_d64_1attn_spw_seed{sd}.pt")
        m = m.to(device)
        lg, pc = infer_v5(m, val_songs, b["feature_mode"], device)
        lp = normalize_logp(lg)
        ev_all = evaluate_top_k_and_slices(val_songs, lp, pc)
        ev_dev = evaluate_top_k_and_slices(val_dev_songs, [lp[i] for i in dev_idx], [pc[i] for i in dev_idx])
        ev_hold = evaluate_top_k_and_slices(val_hold_songs, [lp[i] for i in hold_idx], [pc[i] for i in hold_idx])
        v5b_gold_recs.append({
            "run_name": f"V5B_d64_gold_s{sd}", "seed": sd, "params": sum(p.numel() for p in m.parameters()),
            "val_dev_mm_dirb": ev_dev["dirb"]["mm_macro"], "val_hold_mm_dirb": ev_hold["dirb"]["mm_macro"],
            "val_eval": ev_all,
        })
        v5b_gold_lps.append(lp); v5b_gold_pcs.append(pc)
    agg_v5b_gold = agg_3seed(v5b_gold_recs)

    # Train d_root=64 OOF-Distilled Student across all 3 seeds (42, 101, 202)
    kd64_recs, kd64_lps, kd64_pcs = [], [], []
    for sd in SEEDS:
        rec, lp, pc = train_d64_kd_seed(
            f"V6_oof_kd_d64_s{sd}", train_songs, val_songs, dev_set, hold_set, oof_lp, oof_pc, device, seed=sd,
        )
        kd64_recs.append(rec); kd64_lps.append(lp); kd64_pcs.append(pc)
    agg_kd64 = agg_3seed(kd64_recs)

    # 3-seed ensemble of d64 OOF-KD
    kd64_ens_lp = normalize_logp([np.mean([m[i] for m in kd64_lps], axis=0) for i in range(len(val_songs))])
    kd64_ens_pc = [np.mean([p[i] for p in kd64_pcs], axis=0) for i in range(len(val_songs))]
    ev_kd64_ens = evaluate_top_k_and_slices(val_songs, kd64_ens_lp, kd64_ens_pc)

    best_i = int(np.argmax([r["val_dev_mm_dirb"] for r in kd64_recs]))
    p36_best = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd64_lps[best_i], kd64_pcs[best_i])]
    p36_ens = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd64_ens_lp, kd64_ens_pc)]

    boot_per_seed_vs_v5b = {}
    boot_per_seed_vs_v4 = {}
    for idx_s, sd in enumerate(SEEDS):
        p_g = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(v5b_gold_lps[idx_s], v5b_gold_pcs[idx_s])]
        p_k = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(kd64_lps[idx_s], kd64_pcs[idx_s])]
        boot_per_seed_vs_v5b[str(sd)] = paired_song_bootstrap(val_songs, p_g, p_k, n_boot=1000, seed=42)
        boot_per_seed_vs_v4[str(sd)] = paired_song_bootstrap(val_songs, v4_p36, p_k, n_boot=1000, seed=42)

    boot_best_vs_v4 = paired_song_bootstrap(val_songs, v4_p36, p36_best, n_boot=1000, seed=42)
    boot_ens_vs_v4 = paired_song_bootstrap(val_songs, v4_p36, p36_ens, n_boot=1000, seed=42)

    print("\n=== STAGE 3B SUMMARY (d_root=64, 269,956p, VAL 86 songs) ===", flush=True)
    print(
        f"V5B d64 Gold-Only (3-seed mean):  mm(+B)={agg_v5b_gold['mm_macro_dirb']['mean']:.4f}±{agg_v5b_gold['mm_macro_dirb']['std']:.4f} | "
        f"sp={agg_v5b_gold['sparse_top1']['mean']:.4f} | t3={agg_v5b_gold['top3_micro']['mean']:.4f} | "
        f"chgF1={agg_v5b_gold['exact_chg_f1']['mean']:.4f} | FA/M={agg_v5b_gold['false_alarms']['mean']:.0f}/{agg_v5b_gold['missed_changes']['mean']:.0f} | "
        f"NLL={agg_v5b_gold['nll']['mean']:.4f} ECE={agg_v5b_gold['ece']['mean']:.4f}"
    )
    print(
        f"V6  d64 OOF-KD    (3-seed mean):  mm(+B)={agg_kd64['mm_macro_dirb']['mean']:.4f}±{agg_kd64['mm_macro_dirb']['std']:.4f} | "
        f"sp={agg_kd64['sparse_top1']['mean']:.4f} | t3={agg_kd64['top3_micro']['mean']:.4f} | "
        f"chgF1={agg_kd64['exact_chg_f1']['mean']:.4f} | FA/M={agg_kd64['false_alarms']['mean']:.0f}/{agg_kd64['missed_changes']['mean']:.0f} | "
        f"NLL={agg_kd64['nll']['mean']:.4f} ECE={agg_kd64['ece']['mean']:.4f}"
    )
    print(
        f"V6  d64 OOF-KD Best Single (s={kd64_recs[best_i]['seed']}) vs V4: "
        f"Δmm={boot_best_vs_v4['delta_mm_macro']['mean']:+.4f} CI[{boot_best_vs_v4['delta_mm_macro']['ci95_lo']:+.4f},{boot_best_vs_v4['delta_mm_macro']['ci95_hi']:+.4f}] "
        f"W/L/T={boot_best_vs_v4['win_loss_tie']}"
    )
    print(
        f"V6  d64 OOF-KD 3-seed Ens:        mm(+B)={ev_kd64_ens['dirb']['mm_macro']:.4f} | "
        f"sp={ev_kd64_ens['slices']['sparse']['top1_micro']:.4f} | t3={ev_kd64_ens['slices']['all']['top3_micro']:.4f} | "
        f"chgF1={ev_kd64_ens['dirb']['exact_chg_f1']:.4f} | NLL={ev_kd64_ens['calibration']['nll']:.4f} ECE={ev_kd64_ens['calibration']['ece']:.4f}"
    )

    out = {
        "stage": "V6_stage3b_distill_d64_student",
        "test_untouched": True,
        "locked_kd_cfg": {"alpha_kd": 0.45, "kd_temp": 1.5, "chg_kd_w": 0.30},
        "d64_arch_kwargs": D64_ARCH_KWARGS,
        "v5b_d64_gold_3seed_agg": agg_v5b_gold,
        "v6_d64_oof_kd_3seed_runs": kd64_recs,
        "v6_d64_oof_kd_3seed_agg": agg_kd64,
        "v6_d64_oof_kd_3seed_ensemble_val": ev_kd64_ens,
        "best_single_selected_on_val_dev": {
            "seed": kd64_recs[best_i]["seed"],
            "ckpt_path": kd64_recs[best_i]["ckpt_path"],
            "ckpt_sha256": kd64_recs[best_i]["ckpt_sha256"],
        },
        "bootstrap": {
            "per_seed_vs_v5b_gold": boot_per_seed_vs_v5b,
            "per_seed_vs_v4_locked": boot_per_seed_vs_v4,
            "best_single_vs_v4_locked": boot_best_vs_v4,
            "ens_vs_v4_locked": boot_ens_vs_v4,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = V6_OUT / "stage3b_distill_d64_student.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    status_path = V6_OUT / "STATUS.md"
    prev = status_path.read_text(encoding="utf-8") if status_path.is_file() else ""
    append_md = f"""
## Aşama 3B Özeti — V4 Boyut-Eşdeğer Tekil Öğrenci (`d_root=64`, `269.956` param, kilitli KD `a=0.45, T=1.5`, 3 Seed `42/101/202`, `VAL`)
- **Aynı mimari `V5B` Gold-Only (`3-seed` ort.):** `mm(+B) = {agg_v5b_gold['mm_macro_dirb']['mean']:.4f} ± {agg_v5b_gold['mm_macro_dirb']['std']:.4f}`, `sparse = {agg_v5b_gold['sparse_top1']['mean']:.4f}`, `top-3 = {agg_v5b_gold['top3_micro']['mean']:.4f}`, `chgF1 = {agg_v5b_gold['exact_chg_f1']['mean']:.4f}`, `NLL = {agg_v5b_gold['nll']['mean']:.4f}`, `ECE = {agg_v5b_gold['ece']['mean']:.4f}`.
- **`V6 d64 OOF-KD` (`3-seed` ort.):** `mm(+B) = {agg_kd64['mm_macro_dirb']['mean']:.4f} ± {agg_kd64['mm_macro_dirb']['std']:.4f}`, `sparse = {agg_kd64['sparse_top1']['mean']:.4f}`, `top-3 = {agg_kd64['top3_micro']['mean']:.4f}`, `chgF1 = {agg_kd64['exact_chg_f1']['mean']:.4f}`, `FA/Miss = {agg_kd64['false_alarms']['mean']:.0f}/{agg_kd64['missed_changes']['mean']:.0f}`, `NLL = {agg_kd64['nll']['mean']:.4f}`, `ECE = {agg_kd64['ece']['mean']:.4f}`.
- **Toplam Aşama 3B süresi:** `{out['total_elapsed_s']}s`.
"""
    status_path.write_text(prev + append_md, encoding="utf-8")
    print(f"[V6 Stage 3B] Saved {out_path} in {out['total_elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
