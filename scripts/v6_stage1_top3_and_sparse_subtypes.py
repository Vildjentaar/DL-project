"""Stage 1 (lead_harmony_v6): Top-1/Top-2/Top-3 root+major/minor accuracy & 3-way sparse sub-slice diagnosis on VAL.

STRICT RULES:
- 86 TEST songs are NEVER loaded or evaluated in V6.
- Single-gold-chord evaluation on the exact same 12,688 valid explicit maj/min VAL slots (86 songs).
- Splits sparse slots (<=2 active steps/slot) into 3 mutually exclusive sub-slices:
    1) sparse_empty_slot: 0 active steps (also reports empty_full_bar vs empty_half_bar_only)
    2) sparse_carryover_only: 0 < active_steps <= 2 and 0 new attacks in slot (carried over from previous bar/slot)
    3) sparse_few_new_attacks: 0 < active_steps <= 2 and >= 1 new attack(s) in slot
  Also reports dense_carryover_only (>2 active steps with 0 new attacks) vs dense_with_new_attacks for completeness.
- Compares V4 locked single control vs V5 models (V5B single, V5B+Refiner, V5B 3-seed+Refiner, V4+V5B 6-model+Refiner).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from songgen.cover.band_plan import STEPS
from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from songgen.cover.lead_harmony_v5 import UncertaintyContextRefinerNet, load_v5_checkpoint, v5_mode_dims
from v4_stage1_error_audit import CLEAN_CKPT, EXPECTED_CLEAN_SHA
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    EXPECTED_V4_SHA,
    V4_CKPT,
    V4_DIR,
    calibration_metrics,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import CKPT_DIR as V5_CKPT_DIR, V5_CACHE_PT, infer_v5
from v5_stage3_solution_b_and_multiseed import SEEDS, apply_refiner, normalize_logp

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V5_OUT = H / "outputs/arrangement_lead_harmony_v5"
V6_OUT = H / "outputs/arrangement_lead_harmony_v6"


def compute_slot_activity_subtypes(song: dict) -> dict[str, np.ndarray]:
    """Compute mutually exclusive sparse sub-slices + dense carryover sub-slice strictly from song['lead']."""
    n_s = int(song["n_slots"])
    max_step = n_s * STEPS
    active_steps = np.zeros(n_s, dtype=np.float32)
    new_onsets = np.zeros(n_s, dtype=np.int32)
    carryover_steps = np.zeros(n_s, dtype=np.float32)

    for pos, _pitch, dur in song["lead"]:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0, p1 = max(0, int(pos)), min(max_step, int(pos + dur))
        onset_sl = int(pos) // STEPS if 0 <= int(pos) < max_step else -1
        if 0 <= onset_sl < n_s:
            new_onsets[onset_sl] += 1
        s0 = p0 // STEPS
        s1 = (p1 - 1) // STEPS
        for sl in range(s0, min(n_s, s1 + 1)):
            sl0, sl1 = sl * STEPS, (sl + 1) * STEPS
            ov = min(p1, sl1) - max(p0, sl0)
            if ov > 0:
                active_steps[sl] += ov
                if pos < sl0:
                    carryover_steps[sl] += ov

    # Full-bar emptiness check (both slots of bar b == 0 active steps)
    full_bar_empty = np.zeros(n_s, dtype=bool)
    for b in range(n_s // 2):
        if active_steps[2 * b] <= 1e-6 and active_steps[2 * b + 1] <= 1e-6:
            full_bar_empty[2 * b] = True
            full_bar_empty[2 * b + 1] = True

    sparse = active_steps <= 2.0
    dense = ~sparse
    sparse_empty_slot = active_steps <= 1e-6
    sparse_empty_full_bar = sparse_empty_slot & full_bar_empty
    sparse_empty_half_bar_only = sparse_empty_slot & (~full_bar_empty)
    sparse_carryover_only = sparse & (active_steps > 1e-6) & (new_onsets == 0)
    sparse_few_new_attacks = sparse & (active_steps > 1e-6) & (new_onsets >= 1)

    dense_carryover_only = dense & (new_onsets == 0)
    dense_with_new_attacks = dense & (new_onsets >= 1)

    # Sanity assertions: exact disjoint partition of sparse and of all slots
    assert np.array_equal(
        sparse, sparse_empty_slot | sparse_carryover_only | sparse_few_new_attacks
    ), "Sparse subtypes must partition sparse exactly"
    assert not np.any(sparse_empty_slot & sparse_carryover_only)
    assert not np.any(sparse_empty_slot & sparse_few_new_attacks)
    assert not np.any(sparse_carryover_only & sparse_few_new_attacks)
    assert np.array_equal(dense, dense_carryover_only | dense_with_new_attacks)

    return {
        "active_steps": active_steps,
        "new_onsets": new_onsets,
        "carryover_steps": carryover_steps,
        "sparse": sparse,
        "dense": dense,
        "sparse_empty_slot": sparse_empty_slot,
        "sparse_empty_full_bar": sparse_empty_full_bar,
        "sparse_empty_half_bar_only": sparse_empty_half_bar_only,
        "sparse_carryover_only": sparse_carryover_only,
        "sparse_few_new_attacks": sparse_few_new_attacks,
        "dense_carryover_only": dense_carryover_only,
        "dense_with_new_attacks": dense_with_new_attacks,
    }


def evaluate_top_k_and_slices(
    songs: list[dict],
    logits24_list: list[np.ndarray],
    pchg_list: list[np.ndarray] | None = None,
) -> dict:
    """Evaluate top-1/2/3 root+maj/min (micro & macro), root-only top-1, change F1, FA, Miss, NLL/ECE across slices."""
    lp_list = normalize_logp(logits24_list)
    p36_raw = [chord24_to_36(lp.argmax(-1)) for lp in lp_list]
    ev_raw = eval_val_detailed(songs, p36_raw, pchg_list)
    if pchg_list is not None:
        p36_dirb = [chord24_to_36(boundary_guided_rerank(lp, pc, **DIRB_CFG)) for lp, pc in zip(lp_list, pchg_list)]
        ev_dirb = eval_val_detailed(songs, p36_dirb, pchg_list)
    else:
        ev_dirb = None
    cal = calibration_metrics(songs, logits24_list, temperature=1.0)

    slice_names = [
        "all",
        "dense",
        "dense_with_new_attacks",
        "dense_carryover_only",
        "sparse",
        "sparse_empty_slot",
        "sparse_empty_full_bar",
        "sparse_empty_half_bar_only",
        "sparse_carryover_only",
        "sparse_few_new_attacks",
    ]
    accum = {k: {"n_slots": 0, "t1": 0, "t2": 0, "t3": 0, "root_t1": 0, "root_t3": 0, "nll_sum": 0.0, "song_t1": [], "song_t3": []} for k in slice_names}

    for song, lp in zip(songs, lp_list):
        mm = song["majmin"]
        mmm = mm >= 0
        if not mmm.any():
            continue
        t24 = ((mm // 3) * 2 + (mm % 3)).astype(np.int64)
        st = compute_slot_activity_subtypes(song)
        st["all"] = np.ones(song["n_slots"], dtype=bool)

        order = np.argsort(-lp, axis=-1)  # [T, 24]
        top1_hit = order[:, 0] == t24
        top2_hit = np.any(order[:, :2] == t24[:, None], axis=-1)
        top3_hit = np.any(order[:, :3] == t24[:, None], axis=-1)

        # Root-only top-1 & top-3 (summing major+minor prob per root)
        probs = np.exp(lp)
        root_p = probs.reshape(-1, 12, 2).sum(axis=-1)
        r_order = np.argsort(-root_p, axis=-1)
        t12 = t24 // 2
        rt1_hit = r_order[:, 0] == t12
        rt3_hit = np.any(r_order[:, :3] == t12[:, None], axis=-1)

        nll_slot = -lp[np.arange(len(t24)), np.clip(t24, 0, 23)]

        for k in slice_names:
            mk = mmm & st[k]
            cnt = int(mk.sum())
            if cnt == 0:
                continue
            accum[k]["n_slots"] += cnt
            accum[k]["t1"] += int(top1_hit[mk].sum())
            accum[k]["t2"] += int(top2_hit[mk].sum())
            accum[k]["t3"] += int(top3_hit[mk].sum())
            accum[k]["root_t1"] += int(rt1_hit[mk].sum())
            accum[k]["root_t3"] += int(rt3_hit[mk].sum())
            accum[k]["nll_sum"] += float(nll_slot[mk].sum())
            accum[k]["song_t1"].append(float(top1_hit[mk].mean()))
            accum[k]["song_t3"].append(float(top3_hit[mk].mean()))

    total_slots = max(1, accum["all"]["n_slots"])
    slices_out = {}
    for k in slice_names:
        a = accum[k]
        n = a["n_slots"]
        if n == 0:
            slices_out[k] = {"n_slots": 0}
            continue
        t1 = a["t1"] / n
        t2 = a["t2"] / n
        t3 = a["t3"] / n
        slices_out[k] = {
            "n_slots": n,
            "share_of_val_pct": round(100.0 * n / total_slots, 2),
            "n_songs_present": len(a["song_t1"]),
            "top1_micro": round(t1, 4),
            "top2_micro": round(t2, 4),
            "top3_micro": round(t3, 4),
            "top1_macro": round(float(np.mean(a["song_t1"])), 4),
            "top3_macro": round(float(np.mean(a["song_t3"])), 4),
            "ranking_headroom_t3_minus_t1": round(t3 - t1, 4),
            "outside_top3_rate": round(1.0 - t3, 4),
            "root_top1_micro": round(a["root_t1"] / n, 4),
            "root_top3_micro": round(a["root_t3"] / n, 4),
            "mean_nll": round(a["nll_sum"] / n, 4),
        }

    return {
        "n_songs": len(songs),
        "n_valid_slots": total_slots,
        "raw": ev_raw,
        "dirb": ev_dirb,
        "calibration": {
            "nll": cal["all"]["nll"],
            "brier": cal["all"]["brier"],
            "ece": cal["all"]["ece"],
            "sparse_ece": cal["sparse_le2"]["ece"],
            "dense_ece": cal["dense_gt2"]["ece"],
        },
        "slices": slices_out,
    }


def main() -> int:
    t0 = time.perf_counter()
    V6_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V6 Stage 1] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    # Integrity checks
    v4_sha = sha256_file(V4_CKPT)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert v4_sha == EXPECTED_V4_SHA, f"V4 SHA mismatch: {v4_sha}"
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean planner SHA mismatch: {clean_sha}"

    # Load ONLY val split! NEVER touch test!
    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    val_songs = cache["val"]
    del cache  # explicitly drop train & test references from memory

    print(f"[V6 Stage 1] Loaded VAL only: {len(val_songs)} songs (TEST strictly untouched)")

    # 1) V4 locked single + V4 3-seed
    m_v4_lock, b_v4_lock = load_v4_checkpoint(V4_CKPT)
    m_v4_lock = m_v4_lock.to(device)
    lgs_v4_lock, pcs_v4_lock = raw_logits_and_pchg(m_v4_lock, val_songs, b_v4_lock["feature_mode"], device)
    lp_v4_lock = normalize_logp(lgs_v4_lock)

    v4_lps, v4_pcs = [], []
    for sd in SEEDS:
        m, b = load_v4_checkpoint(V4_DIR / "checkpoints" / f"A5_reg_ema_seed{sd}.pt")
        m = m.to(device)
        lg, pc = raw_logits_and_pchg(m, val_songs, b["feature_mode"], device)
        v4_lps.append(normalize_logp(lg))
        v4_pcs.append(pc)

    # 2) V5B 3-seed + Refiner
    v5_lps, v5_pcs = [], []
    v5_best_lp, v5_best_pc = None, None
    for sd in SEEDS:
        m, b = load_v5_checkpoint(V5_CKPT_DIR / f"V5B_d64_1attn_spw_seed{sd}.pt")
        m = m.to(device)
        lg, pc = infer_v5(m, val_songs, b["feature_mode"], device)
        lp = normalize_logp(lg)
        v5_lps.append(lp)
        v5_pcs.append(pc)
        if sd == 202:
            v5_best_lp, v5_best_pc = lp, pc

    ref_blob = torch.load(V5_CKPT_DIR / "uncertainty_refiner_v5.pt", map_location="cpu", weights_only=False)
    refiner = UncertaintyContextRefinerNet(
        n_scalars=int(ref_blob["n_scalars"]), d_root=int(ref_blob["d_root"]), dropout=0.0
    ).to(device)
    refiner.load_state_dict(ref_blob["state_dict"])
    refiner.eval()

    # Exact V5 ensemble averaging in normalized log-prob space
    v4_ens_lp = normalize_logp([np.mean([m[i] for m in v4_lps], axis=0) for i in range(len(val_songs))])
    v4_ens_pc = [np.mean([p[i] for p in v4_pcs], axis=0) for i in range(len(val_songs))]
    v5_ens_lp = normalize_logp([np.mean([m[i] for m in v5_lps], axis=0) for i in range(len(val_songs))])
    v5_ens_pc = [np.mean([p[i] for p in v5_pcs], axis=0) for i in range(len(val_songs))]
    cross_ens_lp = normalize_logp([0.5 * a + 0.5 * b for a, b in zip(v4_ens_lp, v5_ens_lp)])
    cross_ens_pc = [0.5 * a + 0.5 * b for a, b in zip(v4_ens_pc, v5_ens_pc)]

    lp_v5_best_ref = normalize_logp(apply_refiner(refiner, val_songs, v5_best_lp, device))
    lp_v5_3s_ref = normalize_logp(apply_refiner(refiner, val_songs, v5_ens_lp, device))
    lp_6m_ref = normalize_logp(apply_refiner(refiner, val_songs, cross_ens_lp, device))

    models_to_eval = {
        "V4_locked_single": (lp_v4_lock, pcs_v4_lock),
        "V5B_single_best_s202": (v5_best_lp, v5_best_pc),
        "V5B_single_best_plus_Refiner": (lp_v5_best_ref, v5_best_pc),
        "V5B_3seed_ens_plus_Refiner": (lp_v5_3s_ref, v5_ens_pc),
        "V4_plus_V5B_6model_ens_raw": (cross_ens_lp, cross_ens_pc),
        "V4_plus_V5B_6model_ens_plus_Refiner": (lp_6m_ref, cross_ens_pc),
    }

    results = {}
    for name, (lgs, pcs) in models_to_eval.items():
        res = evaluate_top_k_and_slices(val_songs, lgs, pcs)
        results[name] = res
        s_all = res["slices"]["all"]
        s_sp = res["slices"]["sparse"]
        s_emp = res["slices"]["sparse_empty_slot"]
        s_car = res["slices"]["sparse_carryover_only"]
        s_few = res["slices"]["sparse_few_new_attacks"]
        print(
            f"{name:36s} | mm_macro={res['raw']['mm_macro']:.4f} (+B {res['dirb']['mm_macro']:.4f}) | "
            f"ALL t1/t2/t3={s_all['top1_micro']:.4f}/{s_all['top2_micro']:.4f}/{s_all['top3_micro']:.4f} | "
            f"SP(t1/t3)={s_sp['top1_micro']:.4f}/{s_sp['top3_micro']:.4f} "
            f"[empty={s_emp['top1_micro']:.4f}/{s_emp['top3_micro']:.4f}, "
            f"carry={s_car['top1_micro']:.4f}/{s_car['top3_micro']:.4f}, "
            f"few={s_few['top1_micro']:.4f}/{s_few['top3_micro']:.4f}] | "
            f"chgF1={res['dirb']['exact_chg_f1']:.4f}"
        )

    # Summary of slice counts (identical across all models)
    s0 = results["V4_locked_single"]["slices"]
    slice_counts = {k: {"n_slots": v["n_slots"], "share_of_val_pct": v.get("share_of_val_pct", 0.0)} for k, v in s0.items()}

    report = {
        "stage": "V6_stage1_top3_and_sparse_subtypes",
        "evaluation_note": (
            "Single-gold-chord evaluation on POP909 VAL (86 songs, 12,688 equal valid explicit major/minor slots). "
            "Alternative musically plausible harmonizations are scored strictly against the single annotated gold chord. "
            "86 POP909 TEST songs were NOT loaded or touched."
        ),
        "integrity": {
            "v4_ckpt_sha256": v4_sha,
            "clean_planner_sha256": clean_sha,
            "test_untouched": True,
        },
        "slice_counts": slice_counts,
        "models": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = V6_OUT / "stage1_top3_and_sparse_subtypes.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Initialize STATUS.md
    v4_all = results["V4_locked_single"]["slices"]["all"]
    v5_all = results["V4_plus_V5B_6model_ens_plus_Refiner"]["slices"]["all"]
    v4_sp = results["V4_locked_single"]["slices"]["sparse"]
    v5_sp = results["V4_plus_V5B_6model_ens_plus_Refiner"]["slices"]["sparse"]
    status_md = f"""# Arrangement Lead-Only Harmony V6 — STATUS

- **Durum:** Aşama 1 tamamlandı (Top-1/2/3 & 3'lü seyrek alt-dilim teşhisi, yalnızca `VAL`, `TEST` kapalı).
- **Sonraki adım:** Aşama 2 — İç içe `175 → 350 → 698` veri ölçeği eğrisi + yerel ek veri denetimi.
- **Kilit kontroller:** `lead_harmony_v4.pt` (`{v4_sha[:16]}...`) ve `band_planner_clean_v2.pt` (`{clean_sha[:16]}...`) değişmedi. `TEST` (`86` şarkı) **AÇILMADI**.

## Aşama 1 Özeti (`VAL`, `86` şarkı, `12.688` geçerli slot — tek altın akorla puanlama)
- `V4_locked_single`: `top-1={v4_all['top1_micro']:.4f}`, `top-2={v4_all['top2_micro']:.4f}`, **`top-3={v4_all['top3_micro']:.4f}`** (sıralama payı `t3-t1 = +{v4_all['ranking_headroom_t3_minus_t1']:.4f}`, top-3 dışı `{v4_all['outside_top3_rate']:.4f}`); seyrek (`{v4_sp['n_slots']}` slot): `t1/t3 = {v4_sp['top1_micro']:.4f}/{v4_sp['top3_micro']:.4f}`.
- `V4+V5B 6-model + Refiner`: `top-1={v5_all['top1_micro']:.4f}`, `top-2={v5_all['top2_micro']:.4f}`, **`top-3={v5_all['top3_micro']:.4f}`** (`t3-t1 = +{v5_all['ranking_headroom_t3_minus_t1']:.4f}`, top-3 dışı `{v5_all['outside_top3_rate']:.4f}`); seyrek: `t1/t3 = {v5_sp['top1_micro']:.4f}/{v5_sp['top3_micro']:.4f}`.
- Seyrek alt-dilimler (`{v4_sp['n_slots']}` slot): `sparse_empty_slot={s0['sparse_empty_slot']['n_slots']}` (tam boş ölçü `{s0['sparse_empty_full_bar']['n_slots']}`, yarım ölçü boş `{s0['sparse_empty_half_bar_only']['n_slots']}`), `sparse_carryover_only={s0['sparse_carryover_only']['n_slots']}`, `sparse_few_new_attacks={s0['sparse_few_new_attacks']['n_slots']}`.
"""
    (V6_OUT / "STATUS.md").write_text(status_md, encoding="utf-8")
    print(f"[V6 Stage 1] Saved {out_path} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
