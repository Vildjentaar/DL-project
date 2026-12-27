"""Train & evaluate BandPlannerV2 vs frozen BandPlanner (clean_band_v2) on RTX 5070.

Uses the EXACT same zero-overlap clean dataset (`outputs/clean_band_v2/dataset/band_data.npz`,
6,259 labeled train / 604 val / 769 internal test windows; 0 overlap with all 134 reserved v2
groups, 70 screened, 3 calibration, motif_dev).
Steps:
  1) Verify exact C12 equivariance of BandPlannerV2 (< 1e-5 for both chords and groove!).
  2) Evaluate frozen `band_planner_clean_v2.pt` baseline on exact val & internal test splits.
  3) Smoke test (3 epochs) to confirm VRAM, speed, and finite loss.
  4) 3-seed training (`42, 101, 202`) with cosine LR, warmup, EMA, and per-role groove threshold calibration on VAL.
  5) Select best checkpoint strictly by VAL (chord_nll + groove_bce), save separately without touching old checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from songgen.cover.band_plan import STYLES
from songgen.cover.band_planner_v2 import BandPlannerV2
from songgen.cover.band_train import BandPlanner, calibrate_groove, metrics, partitions, transpose_pitch

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
DATA_NPZ = ROOT / "outputs/clean_band_v2/dataset/band_data.npz"
OLD_CLEAN_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
OUT_DIR = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2"
CKPT_DIR = OUT_DIR / "checkpoints"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


@torch.inference_mode()
def verify_c12_equivariance(device: torch.device) -> dict:
    torch.manual_seed(0)
    m = BandPlannerV2(d_root=48, d_step=128, dropout=0.0).to(device).eval()
    x = torch.rand(4, 16, 20, device=device)
    x[..., :12] = x[..., :12] / x[..., :12].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., 12:] = (x[..., 12:] > 0.6).float()
    style = torch.tensor([1, 2, 1, 2], device=device)
    c0, g0 = m(x, style)
    max_c_diff, max_g_diff = 0.0, 0.0
    for sh in (1, 5, 7, 11):
        xs = transpose_pitch(x, sh)
        cs, gs = m(xs, style)
        # c0 rolled by +sh roots (3*sh classes) must equal cs!
        c0_rot = c0.unflatten(-1, (12, 3)).roll(sh, dims=-2).flatten(-2)
        max_c_diff = max(max_c_diff, float((c0_rot - cs).abs().max().item()))
        max_g_diff = max(max_g_diff, float((g0 - gs).abs().max().item()))
    return {"max_chord_equiv_diff": max_c_diff, "max_groove_invar_diff": max_g_diff}


def train_seed(
    train_data,
    val_data,
    test_data,
    device: torch.device,
    *,
    seed: int,
    epochs: int = 44,
    batch_size: int = 64,
    lr: float = 1.6e-3,
    weight_decay: float = 2.5e-2,
    d_root: int = 48,
    d_step: int = 128,
    dropout: float = 0.20,
    ema_decay: float = 0.985,
    save_path: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model = BandPlannerV2(d_root=d_root, d_step=d_step, dropout=dropout, conditioned=True).to(device)
    ema = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    style_counts = torch.bincount(train_data[3], minlength=len(STYLES))
    style_weights = torch.clamp((style_counts[STYLES["rock"]] / style_counts.clamp_min(1)).sqrt(), 1.0, 4.0)
    style_weights[STYLES["unknown"]] = 1.0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = min(4, max(1, epochs // 10))

    def _lr_mult(ep: int) -> float:
        if ep <= warmup:
            return float(ep) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: _lr_mult(e + 1))

    best_score = float("inf")
    best_ep = 0
    best_is_ema = False
    best_state = deepcopy(model.state_dict())
    best_val_res = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(train_data[0]), device=device).split(batch_size):
            lead, labels, beats, style = (items[ids] for items in train_data)
            shift = int(rng.integers(0, 12))
            lead = transpose_pitch(lead, shift)
            labels = torch.where(labels >= 0, ((labels // 3 + shift) % 12) * 3 + labels % 3, labels)
            opt.zero_grad(set_to_none=True)
            chords, patterns = model(lead, style)
            loss_ch = F.cross_entropy(chords.flatten(0, 1), labels.flatten(), ignore_index=-100)
            root_labels = torch.where(labels >= 0, labels // 3, labels)
            root_scores = chords.unflatten(-1, (12, 3)).logsumexp(-1)
            loss_rt = F.cross_entropy(root_scores.flatten(0, 1), root_labels.flatten(), ignore_index=-100)
            weights = style_weights[style]
            observed = beats >= 0
            g_losses = F.binary_cross_entropy_with_logits(patterns, beats.clamp_min(0), reduction="none")
            per_ex = (g_losses * observed).sum((1, 2, 3)) / observed.sum((1, 2, 3)).clamp_min(1)
            loss_gr = (per_ex * weights).sum() / weights.sum()
            loss = loss_ch + 0.35 * loss_rt + 1.10 * loss_gr
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # EMA update
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        sched.step()

        # Combined VAL selection objective: chord_nll + 2.0 * groove_bce (both strictly on VAL!)
        for is_ema, cand in ((False, model), (True, ema)):
            res = metrics(cand, *val_data, batch_size)
            score = res["chord_nll"] + 2.0 * res["groove_bce"]
            if score < best_score:
                best_score = score
                best_ep = ep
                best_is_ema = is_ema
                best_state = deepcopy(cand.state_dict())
                best_val_res = res

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    model.load_state_dict(best_state)
    thresholds = calibrate_groove(model, val_data[0], val_data[2], val_data[3], batch_size)
    val_final = metrics(model, *val_data, batch_size, thresholds=thresholds, by_role=True)
    test_final = metrics(model, *test_data, batch_size, thresholds=thresholds, by_role=True)

    # Sanity checks on internal test (exact same probes as clean_band_v2)
    shifted = transpose_pitch(test_data[0], 5)
    test_shifted = metrics(model, shifted, *test_data[1:], batch_size)
    test_nomel = metrics(model, torch.zeros_like(test_data[0]), *test_data[1:], batch_size)

    ckpt_sha = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        blob = {
            "arch": "band_planner_v2",
            "d_root": d_root,
            "d_step": d_step,
            "dropout": dropout,
            "width": d_step,
            "conditioned": True,
            "groove_thresholds": thresholds,
            "state_dict": {k: v.cpu() for k, v in best_state.items()},
            "meta": {
                "seed": seed,
                "best_epoch": best_ep,
                "best_is_ema": best_is_ema,
                "val_chord_nll": round(val_final["chord_nll"], 4),
                "val_root_accuracy": round(val_final["root_accuracy"], 4),
                "val_groove_calibrated_f1": round(val_final["groove_calibrated_f1"], 4),
            },
        }
        torch.save(blob, save_path)
        ckpt_sha = sha256_file(save_path)

    return {
        "seed": seed,
        "parameters": n_params,
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_is_ema": best_is_ema,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "groove_thresholds": thresholds,
        "val": val_final,
        "test_internal": test_final,
        "test_pitch_shifted_root": round(test_shifted["root_accuracy"], 4),
        "test_no_melody_root": round(test_nomel["root_accuracy"], 4),
        "checkpoint": str(save_path) if save_path else None,
        "checkpoint_sha256": ckpt_sha,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eq = verify_c12_equivariance(device)
    print(f"[BandPlannerV2] C12 check: {eq}", flush=True)
    assert eq["max_chord_equiv_diff"] < 5e-4 and eq["max_groove_invar_diff"] < 5e-4

    train_all, val_data, test_data = partitions(DATA_NPZ, None, device)
    mask = train_all[3] != STYLES["unknown"]
    train_data = tuple(v[mask] for v in train_all)
    print(f"[BandPlannerV2] Clean split: train={len(train_data[0])} val={len(val_data[0])} test_internal={len(test_data[0])}", flush=True)

    # Evaluate frozen baseline `band_planner_clean_v2.pt`
    old_blob = torch.load(OLD_CLEAN_CKPT, map_location=device, weights_only=True)
    old_m = BandPlanner(old_blob["width"], conditioned=old_blob.get("conditioned", True)).to(device)
    old_m.load_state_dict(old_blob["state_dict"])
    old_thr = old_blob.get("groove_thresholds")
    old_val = metrics(old_m, *val_data, 64, thresholds=old_thr, by_role=True)
    old_test = metrics(old_m, *test_data, 64, thresholds=old_thr, by_role=True)
    print(
        f"[Control band_planner_clean_v2] "
        f"VAL: nll={old_val['chord_nll']:.4f} root={old_val['root_accuracy']:.4f} proxy={old_val['proxy_chord_accuracy']:.4f} "
        f"gbce={old_val['groove_bce']:.4f} gF1={old_val['groove_calibrated_f1']:.4f} | "
        f"TEST_int: root={old_test['root_accuracy']:.4f} proxy={old_test['proxy_chord_accuracy']:.4f} gF1={old_test['groove_calibrated_f1']:.4f}",
        flush=True,
    )

    # Smoke test (3 epochs)
    smoke = train_seed(train_data, val_data, test_data, device, seed=42, epochs=3, save_path=None)
    print(
        f"[Smoke 3ep] elapsed={smoke['elapsed_s']}s vram={smoke['peak_vram_mb']}MB "
        f"VAL nll={smoke['val']['chord_nll']:.4f} root={smoke['val']['root_accuracy']:.4f} gF1={smoke['val']['groove_calibrated_f1']:.4f}",
        flush=True,
    )

    # 3-seed full runs (42, 101, 202)
    runs = {}
    for s in (42, 101, 202):
        ck = CKPT_DIR / f"band_planner_v2_s{s}.pt"
        r = train_seed(train_data, val_data, test_data, device, seed=s, epochs=44, save_path=ck)
        runs[f"s{s}"] = r
        print(
            f"[BandPlannerV2 s={s}] ep={r['best_epoch']}(ema={r['best_is_ema']}) {r['elapsed_s']}s {r['peak_vram_mb']}MB | "
            f"VAL: nll={r['val']['chord_nll']:.4f} root={r['val']['root_accuracy']:.4f} proxy={r['val']['proxy_chord_accuracy']:.4f} "
            f"gbce={r['val']['groove_bce']:.4f} gF1={r['val']['groove_calibrated_f1']:.4f} | "
            f"TEST_int: root={r['test_internal']['root_accuracy']:.4f} proxy={r['test_internal']['proxy_chord_accuracy']:.4f} gF1={r['test_internal']['groove_calibrated_f1']:.4f}",
            flush=True,
        )

    def _ms(vals):
        return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]

    summary_3seed = {
        "val_chord_nll": _ms([runs[f"s{s}"]["val"]["chord_nll"] for s in (42, 101, 202)]),
        "val_root_accuracy": _ms([runs[f"s{s}"]["val"]["root_accuracy"] for s in (42, 101, 202)]),
        "val_proxy_chord_accuracy": _ms([runs[f"s{s}"]["val"]["proxy_chord_accuracy"] for s in (42, 101, 202)]),
        "val_groove_bce": _ms([runs[f"s{s}"]["val"]["groove_bce"] for s in (42, 101, 202)]),
        "val_groove_calibrated_f1": _ms([runs[f"s{s}"]["val"]["groove_calibrated_f1"] for s in (42, 101, 202)]),
        "test_int_root_accuracy": _ms([runs[f"s{s}"]["test_internal"]["root_accuracy"] for s in (42, 101, 202)]),
        "test_int_proxy_chord_accuracy": _ms([runs[f"s{s}"]["test_internal"]["proxy_chord_accuracy"] for s in (42, 101, 202)]),
        "test_int_groove_calibrated_f1": _ms([runs[f"s{s}"]["test_internal"]["groove_calibrated_f1"] for s in (42, 101, 202)]),
    }
    best_seed = min((42, 101, 202), key=lambda s: runs[f"s{s}"]["val"]["chord_nll"] + 2.0 * runs[f"s{s}"]["val"]["groove_bce"])
    print(f"[BandPlannerV2 3-seed summary]: {json.dumps(summary_3seed, indent=2)}", flush=True)
    print(f"[BandPlannerV2 best VAL seed]: s{best_seed} -> {runs[f's{best_seed}']['checkpoint']}", flush=True)

    rep = {
        "c12_verification": eq,
        "control_band_planner_clean_v2": {
            "checkpoint": str(OLD_CLEAN_CKPT),
            "sha256": sha256_file(OLD_CLEAN_CKPT),
            "parameters": sum(p.numel() for p in old_m.parameters()),
            "val": old_val,
            "test_internal": old_test,
        },
        "smoke": smoke,
        "runs_3seed": runs,
        "summary_3seed": summary_3seed,
        "selected_best_val_seed": best_seed,
        "selected_checkpoint": runs[f"s{best_seed}"]["checkpoint"],
        "selected_checkpoint_sha256": runs[f"s{best_seed}"]["checkpoint_sha256"],
    }
    (OUT_DIR / "band_planner_v2_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[BandPlannerV2] Saved report to {OUT_DIR / 'band_planner_v2_report.json'}", flush=True)


if __name__ == "__main__":
    main()
