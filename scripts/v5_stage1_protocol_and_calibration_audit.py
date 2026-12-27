"""Stage 1 (lead_harmony_v5): Protocol verification, group-disjoint inner VAL split (VAL_DEV / VAL_HOLD),
and comprehensive V4 uncertainty & calibration audit (NLL, Brier, ECE, reliability diagram, risk-coverage,
top-1/2/3, sparse vs dense, out-of-fold temperature scaling, and V4 3-seed ensemble baseline).

STRICT RULES:
- 86 TEST songs are NEVER loaded or touched in this script.
- Analysis & classification metrics ONLY (no MIDI/cover/audio generation).
- All inputs are strictly melody-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_plan import STEPS
from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from v4_stage1_error_audit import CLEAN_CKPT, EXPECTED_CLEAN_SHA
from v4_stage2_experiments import V4_CACHE_PT, eval_val_detailed, infer_songs_v4

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
V4_DIR = H / "outputs/arrangement_lead_harmony_v4"
V4_CKPT = V4_DIR / "lead_harmony_v4.pt"
EXPECTED_V4_SHA = "92f838c08c6afeb259c198fe621726f0f9a8e328857668452cb231ae7f797c65"
MANIFEST_CSV = V4_DIR / "pop909_split_manifest.csv"
OUT = H / "outputs/arrangement_lead_harmony_v5"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_val_inner_split(manifest: list[dict], seed: int = 42) -> dict:
    """Partition 86 VAL songs (85 unique composition groups) into two group-disjoint halves: VAL_DEV and VAL_HOLD."""
    val_rows = [r for r in manifest if r["split"] == "val"]
    by_grp: dict[str, list[str]] = {}
    for r in val_rows:
        by_grp.setdefault(r["composition_group"], []).append(r["piece_id"])
    grp_ids = sorted(by_grp.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(grp_ids))
    dev_pids, hold_pids = [], []
    dev_grps, hold_grps = set(), set()
    for i, idx in enumerate(perm):
        g = grp_ids[int(idx)]
        if i % 2 == 0:
            dev_grps.add(g)
            dev_pids.extend(by_grp[g])
        else:
            hold_grps.add(g)
            hold_pids.extend(by_grp[g])
    assert len(dev_grps & hold_grps) == 0
    assert len(set(dev_pids) & set(hold_pids)) == 0
    return {
        "seed": seed,
        "val_dev_piece_ids": sorted(dev_pids),
        "val_hold_piece_ids": sorted(hold_pids),
        "n_val_dev_songs": len(dev_pids),
        "n_val_hold_songs": len(hold_pids),
        "n_val_dev_groups": len(dev_grps),
        "n_val_hold_groups": len(hold_grps),
        "group_overlap": len(dev_grps & hold_grps),
    }


def compute_sparse_mask(song: dict) -> np.ndarray:
    """Return bool mask [n_slots] where melody active steps <= 2 (identical to V4 sparse slice)."""
    n_s = song["n_slots"]
    dur_slot = np.zeros(n_s, dtype=np.float32)
    for pos, _, dur in song["lead"]:
        s0, s1 = max(0, pos // STEPS), min(n_s - 1, (pos + max(1, dur) - 1) // STEPS)
        for sl in range(s0, s1 + 1):
            ov = min(pos + dur, (sl + 1) * STEPS) - max(pos, sl * STEPS)
            if ov > 0:
                dur_slot[sl] += ov
    return dur_slot <= 2.0


def calibration_metrics(
    songs: list[dict],
    logits24_list: list[np.ndarray],
    *,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> dict:
    """Compute NLL, multi-class Brier, ECE, reliability diagram, risk-coverage, top-1/2/3, and sparse/dense breakdown."""
    all_probs = []
    all_targets = []
    all_sparse = []
    all_nll = []

    for song, lg in zip(songs, logits24_list):
        mm = song["majmin"]
        mmm = mm >= 0
        if not mmm.any():
            continue
        t24 = ((mm[mmm] // 3) * 2 + (mm[mmm] % 3)).astype(np.int64)
        scaled = lg[mmm] / float(temperature)
        scaled = scaled - np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
        probs = np.exp(scaled)
        nll = -scaled[np.arange(len(t24)), t24]

        sp_mask = compute_sparse_mask(song)[mmm]
        all_probs.append(probs)
        all_targets.append(t24)
        all_sparse.append(sp_mask)
        all_nll.append(nll)

    probs = np.concatenate(all_probs, axis=0)      # [N, 24]
    targets = np.concatenate(all_targets, axis=0)  # [N]
    sparse = np.concatenate(all_sparse, axis=0)    # [N]
    nlls = np.concatenate(all_nll, axis=0)         # [N]

    def _subset_stats(mask: np.ndarray, include_curves: bool = False) -> dict:
        p = probs[mask]
        y = targets[mask]
        nl = nlls[mask]
        n = len(y)
        order = np.argsort(-p, axis=-1)
        pred = order[:, 0]
        conf = p[np.arange(n), pred]
        correct = (pred == y).astype(np.float64)

        top1 = float(correct.mean())
        top2 = float(np.any(order[:, :2] == y[:, None], axis=-1).mean())
        top3 = float(np.any(order[:, :3] == y[:, None], axis=-1).mean())
        mean_nll = float(nl.mean())

        # Multi-class Brier score: mean over samples of sum_c (p_c - 1[c==y])^2
        one_hot = np.zeros_like(p)
        one_hot[np.arange(n), y] = 1.0
        brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))

        # ECE & reliability diagram (equal-width bins in [0, 1])
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        rel_bins = []
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            in_b = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
            cnt = int(in_b.sum())
            if cnt > 0:
                avg_c = float(conf[in_b].mean())
                avg_a = float(correct[in_b].mean())
                ece += (cnt / n) * abs(avg_a - avg_c)
                if include_curves:
                    rel_bins.append({
                        "bin": f"[{lo:.2f},{hi:.2f}]", "count": cnt,
                        "avg_conf": round(avg_c, 4), "avg_acc": round(avg_a, 4),
                        "gap_conf_minus_acc": round(avg_c - avg_a, 4),
                    })
            elif include_curves:
                rel_bins.append({"bin": f"[{lo:.2f},{hi:.2f}]", "count": 0, "avg_conf": None, "avg_acc": None, "gap_conf_minus_acc": None})

        # High-confidence error rates
        hc70 = conf >= 0.70
        hc85 = conf >= 0.85
        res = {
            "n_slots": n,
            "top1": round(top1, 4),
            "top2": round(top2, 4),
            "top3": round(top3, 4),
            "nll": round(mean_nll, 4),
            "brier": round(brier, 4),
            "ece": round(float(ece), 4),
            "mean_conf": round(float(conf.mean()), 4),
            "hc70_count": int(hc70.sum()),
            "hc70_err_rate": round(float(1.0 - correct[hc70].mean()), 4) if hc70.any() else None,
            "hc85_count": int(hc85.sum()),
            "hc85_err_rate": round(float(1.0 - correct[hc85].mean()), 4) if hc85.any() else None,
        }
        if include_curves:
            res["reliability_diagram"] = rel_bins
            # Risk-coverage curve (sorted by confidence descending; strictly diagnostic!)
            idx_c = np.argsort(-conf)
            corr_sorted = correct[idx_c]
            rc = []
            for cov_pct in (100, 90, 80, 70, 60, 50, 40, 30):
                k = max(1, int(round(n * cov_pct / 100.0)))
                acc_k = float(corr_sorted[:k].mean())
                rc.append({
                    "coverage_pct": cov_pct, "n_covered": k,
                    "accuracy": round(acc_k, 4), "risk_error_rate": round(1.0 - acc_k, 4),
                    "conf_threshold": round(float(conf[idx_c[k - 1]]), 4),
                })
            res["risk_coverage"] = rc
        return res

    return {
        "temperature": round(float(temperature), 4),
        "all": _subset_stats(np.ones(len(targets), dtype=bool), include_curves=True),
        "sparse_le2": _subset_stats(sparse, include_curves=False),
        "dense_gt2": _subset_stats(~sparse, include_curves=False),
    }


def fit_temperature(songs: list[dict], logits24_list: list[np.ndarray]) -> float:
    """Fit single scalar temperature T > 0 minimizing NLL strictly on the provided fit subset."""
    lgs, ys = [], []
    for song, lg in zip(songs, logits24_list):
        mm = song["majmin"]
        mmm = mm >= 0
        if mmm.any():
            lgs.append(torch.from_numpy(lg[mmm]))
            ys.append(torch.from_numpy(((mm[mmm] // 3) * 2 + (mm[mmm] % 3)).astype(np.int64)))
    x_lg = torch.cat(lgs, dim=0)
    y_t = torch.cat(ys, dim=0)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50)

    def closure():
        opt.zero_grad()
        t_val = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.cross_entropy(x_lg / t_val, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


@torch.inference_mode()
def raw_logits_and_pchg(model: torch.nn.Module, songs: list[dict], fmode: str, device: torch.device) -> tuple[list[np.ndarray], list[np.ndarray]]:
    from songgen.cover.lead_harmony_v4 import slice_feature_mode
    model.eval()
    lgs, pcs = [], []
    for s in songs:
        xf = slice_feature_mode(s["feats_v4"], fmode)
        x = torch.from_numpy(xf).unsqueeze(0).to(device)
        out = model(x)
        lgs.append(out["chord24_logits"][0].cpu().numpy())
        pcs.append(torch.sigmoid(out["change_logits"][0]).cpu().numpy())
    return lgs, pcs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v4_sha = sha256_file(V4_CKPT)
    clean_sha = sha256_file(CLEAN_CKPT)
    assert v4_sha == EXPECTED_V4_SHA, f"V4 SHA mismatch: {v4_sha}"
    assert clean_sha == EXPECTED_CLEAN_SHA, f"Clean planner SHA mismatch: {clean_sha}"

    with MANIFEST_CSV.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    groups = {sp: {r["composition_group"] for r in manifest if r["split"] == sp} for sp in ("train", "val", "test")}
    split_check = {
        "counts": {sp: sum(1 for r in manifest if r["split"] == sp) for sp in ("train", "val", "test")},
        "unique_groups": {sp: len(groups[sp]) for sp in ("train", "val", "test")},
        "overlaps": {
            "train_val": len(groups["train"] & groups["val"]),
            "train_test": len(groups["train"] & groups["test"]),
            "val_test": len(groups["val"] & groups["test"]),
        },
    }
    assert all(v == 0 for v in split_check["overlaps"].values())

    # Build & save deterministic group-disjoint VAL_DEV / VAL_HOLD inner split
    inner = build_val_inner_split(manifest, seed=42)
    (OUT / "val_inner_split.json").write_text(json.dumps(inner, indent=2) + "\n", encoding="utf-8")
    (OUT / "pop909_split_manifest.csv").write_text(MANIFEST_CSV.read_text(encoding="utf-8"), encoding="utf-8")
    dev_set = set(inner["val_dev_piece_ids"])
    hold_set = set(inner["val_hold_piece_ids"])

    # Load ONLY VAL songs (86) — TEST is NOT accessed!
    full = torch.load(V4_CACHE_PT, map_location="cpu", weights_only=False)
    val_songs = full["val"]
    val_dev_songs = [s for s in val_songs if s["piece_id"] in dev_set]
    val_hold_songs = [s for s in val_songs if s["piece_id"] in hold_set]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v4_m, v4_blob = load_v4_checkpoint(V4_CKPT)
    v4_m = v4_m.to(device).eval()
    fmode = v4_blob["feature_mode"]
    rcfg = v4_blob["rerank_cfg"]

    lgs_all, pcs_all = raw_logits_and_pchg(v4_m, val_songs, fmode, device)
    lgs_dev = [lg for s, lg in zip(val_songs, lgs_all) if s["piece_id"] in dev_set]
    lgs_hold = [lg for s, lg in zip(val_songs, lgs_all) if s["piece_id"] in hold_set]

    # Verify exact V4 locked VAL metrics (raw & reranked)
    lp_all = [lg - np.logaddexp.reduce(lg, axis=-1, keepdims=True) for lg in lgs_all]
    v4_raw_ev = eval_val_detailed(val_songs, [chord24_to_36(lp.argmax(-1)) for lp in lp_all], pcs_all)
    v4_locked_ev = eval_val_detailed(val_songs, [chord24_to_36(boundary_guided_rerank(lp, pc, **rcfg)) for lp, pc in zip(lp_all, pcs_all)], pcs_all)

    # Uncalibrated V4 metrics on full VAL, VAL_DEV, VAL_HOLD
    cal_uncal_all = calibration_metrics(val_songs, lgs_all, temperature=1.0)
    cal_uncal_hold = calibration_metrics(val_hold_songs, lgs_hold, temperature=1.0)

    # Honest out-of-fold 2-fold group-CV Temperature Scaling (fit on DEV -> eval on HOLD, and vice versa!)
    T_dev = fit_temperature(val_dev_songs, lgs_dev)
    T_hold = fit_temperature(val_hold_songs, lgs_hold)
    cal_ts_hold = calibration_metrics(val_hold_songs, lgs_hold, temperature=T_dev)
    # Full out-of-fold calibrated logits across all 86 VAL songs
    lgs_oof_ts = [lg / (T_dev if s["piece_id"] in hold_set else T_hold) for s, lg in zip(val_songs, lgs_all)]
    cal_ts_oof_all = calibration_metrics(val_songs, lgs_oof_ts, temperature=1.0)

    # Also evaluate V4 3-seed ensemble (existing V4 A5_reg_ema seeds 42, 101, 202) on VAL as Solution B baseline!
    v4_3seed_lgs = []
    v4_3seed_pcs = []
    for sd in (42, 101, 202):
        ck = V4_DIR / "checkpoints" / f"A5_reg_ema_seed{sd}.pt"
        ms, b = load_v4_checkpoint(ck)
        ms = ms.to(device).eval()
        ls, ps = raw_logits_and_pchg(ms, val_songs, b["feature_mode"], device)
        v4_3seed_lgs.append(ls)
        v4_3seed_pcs.append(ps)
    # Ensemble in log-probability space (average log_softmax across 3 seeds)
    ens_lgs = [
        np.mean([ls[i] - np.logaddexp.reduce(ls[i], axis=-1, keepdims=True) for ls in v4_3seed_lgs], axis=0)
        for i in range(len(val_songs))
    ]
    ens_pcs = [np.mean([ps[i] for ps in v4_3seed_pcs], axis=0) for i in range(len(val_songs))]
    ens_raw_ev = eval_val_detailed(val_songs, [chord24_to_36(lg.argmax(-1)) for lg in ens_lgs], ens_pcs)
    ens_rerank_ev = eval_val_detailed(val_songs, [chord24_to_36(boundary_guided_rerank(lg, pc, **rcfg)) for lg, pc in zip(ens_lgs, ens_pcs)], ens_pcs)
    ens_cal_uncal = calibration_metrics(val_songs, ens_lgs, temperature=1.0)
    T_ens_dev = fit_temperature(val_dev_songs, [lg for s, lg in zip(val_songs, ens_lgs) if s["piece_id"] in dev_set])
    T_ens_hold = fit_temperature(val_hold_songs, [lg for s, lg in zip(val_songs, ens_lgs) if s["piece_id"] in hold_set])
    ens_lgs_oof = [lg / (T_ens_dev if s["piece_id"] in hold_set else T_ens_hold) for s, lg in zip(val_songs, ens_lgs)]
    ens_cal_oof = calibration_metrics(val_songs, ens_lgs_oof, temperature=1.0)

    report = {
        "protocol_verification": {
            "v4_checkpoint": str(V4_CKPT), "v4_sha256": v4_sha,
            "clean_planner_sha256": clean_sha,
            "split_integrity": split_check,
            "inner_val_split": inner,
            "test_untouched": True,
        },
        "v4_locked_repro_val": {"raw": v4_raw_ev, "locked_with_dirb": v4_locked_ev},
        "v4_single_calibration_val": {
            "uncalibrated_full_val": cal_uncal_all,
            "uncalibrated_val_hold": cal_uncal_hold,
            "temp_fit_on_val_dev": round(T_dev, 4),
            "temp_fit_on_val_hold": round(T_hold, 4),
            "temp_scaled_val_hold_using_T_dev": cal_ts_hold,
            "temp_scaled_oof_full_val": cal_ts_oof_all,
        },
        "v4_3seed_ensemble_val": {
            "raw_metrics": ens_raw_ev,
            "reranked_metrics": ens_rerank_ev,
            "uncalibrated": ens_cal_uncal,
            "temp_fit_dev": round(T_ens_dev, 4),
            "temp_fit_hold": round(T_ens_hold, 4),
            "temp_scaled_oof_full_val": ens_cal_oof,
        },
    }
    (OUT / "stage1_v4_calibration_and_protocol.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== STAGE 1: PROTOCOL & V4 CALIBRATION AUDIT (VAL ONLY, TEST CLOSED) ===")
    print(f"V4 locked repro VAL: mm_macro={v4_locked_ev['mm_macro']} mm_micro={v4_locked_ev['mm_micro']} chgF1={v4_locked_ev['exact_chg_f1']}")
    print(f"V4 single uncal  VAL: top1={cal_uncal_all['all']['top1']} top2={cal_uncal_all['all']['top2']} top3={cal_uncal_all['all']['top3']} NLL={cal_uncal_all['all']['nll']} Brier={cal_uncal_all['all']['brier']} ECE={cal_uncal_all['all']['ece']} | sparse={cal_uncal_all['sparse_le2']['top1']} (ECE={cal_uncal_all['sparse_le2']['ece']}) | dense={cal_uncal_all['dense_gt2']['top1']} (ECE={cal_uncal_all['dense_gt2']['ece']})")
    print(f"V4 single OOF-TS VAL (T_dev={T_dev:.3f}, T_hold={T_hold:.3f}): top1={cal_ts_oof_all['all']['top1']} NLL={cal_ts_oof_all['all']['nll']} Brier={cal_ts_oof_all['all']['brier']} ECE={cal_ts_oof_all['all']['ece']} | sparse_ECE={cal_ts_oof_all['sparse_le2']['ece']} dense_ECE={cal_ts_oof_all['dense_gt2']['ece']}")
    print(f"V4 3-seed ens    VAL: raw_mm={ens_raw_ev['mm_macro']} rerank_mm={ens_rerank_ev['mm_macro']} chgF1={ens_rerank_ev['exact_chg_f1']} FA={ens_rerank_ev['false_alarms']} Miss={ens_rerank_ev['missed_changes']}")
    print(f"V4 3-seed uncal  VAL: top1={ens_cal_uncal['all']['top1']} NLL={ens_cal_uncal['all']['nll']} Brier={ens_cal_uncal['all']['brier']} ECE={ens_cal_uncal['all']['ece']} | sparse={ens_cal_uncal['sparse_le2']['top1']} dense={ens_cal_uncal['dense_gt2']['top1']}")
    print(f"V4 3-seed OOF-TS VAL: top1={ens_cal_oof['all']['top1']} NLL={ens_cal_oof['all']['nll']} Brier={ens_cal_oof['all']['brier']} ECE={ens_cal_oof['all']['ece']} | sparse_ECE={ens_cal_oof['sparse_le2']['ece']} dense_ECE={ens_cal_oof['dense_gt2']['ece']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
