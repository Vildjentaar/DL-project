"""Train BandPlannerV2b (C12-Equivariant Harmony + Global 8-Bar Slot Groove Transformer + 128-Step Coupled Refinement).

Diagnosed from BandPlannerV2:
- BandPlannerV2 gained +3.75 VAL / +4.49 TEST_int root accuracy (-0.103 NLL) over `band_planner_clean_v2`,
  but groove stayed flat (`val_groove_bce 0.4020` vs `0.4014`, `val_gF1 0.6573` vs `0.6636`) because the groove
  branch lacked a global 8-bar slot-level self-attention path and overfit after epoch 7 (`dropout=0.20, d_step=128`).
- BandPlannerV2b adds `use_slot_attn=True` (2-layer global slot rhythm Transformer residual) + stronger groove
  regularization (`d_step=96, dropout=0.26, lr=1.2e-3, epochs=26`) to improve BOTH harmony AND groove!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from songgen.cover.band_plan import STYLES
from songgen.cover.band_planner_v2 import BandPlannerV2
from songgen.cover.band_train import BandPlanner, metrics, partitions, transpose_pitch
from train_band_planner_v2 import DATA_NPZ, OLD_CLEAN_CKPT, sha256_file, train_seed

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_model_dev_v3/band_planner_v2b"
CKPT_DIR = OUT_DIR / "checkpoints"


def train_seed_v2b(train_data, val_data, test_data, device, *, seed: int, epochs: int = 28, save_path: Path | None = None) -> dict:
    # Reuse exact same clean training loop with use_slot_attn=True!
    import time
    from copy import deepcopy
    from torch import nn
    import torch.nn.functional as F
    from songgen.cover.band_train import calibrate_groove

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    d_root, d_step, dropout, lr, wd, batch_size, ema_decay = 48, 96, 0.26, 1.2e-3, 3.0e-2, 64, 0.985
    model = BandPlannerV2(d_root=d_root, d_step=d_step, dropout=dropout, conditioned=True, use_slot_attn=True).to(device)
    ema = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    style_counts = torch.bincount(train_data[3], minlength=len(STYLES))
    style_weights = torch.clamp((style_counts[STYLES["rock"]] / style_counts.clamp_min(1)).sqrt(), 1.0, 4.0)
    style_weights[STYLES["unknown"]] = 1.0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup = 3

    def _lr_mult(ep: int) -> float:
        if ep <= warmup:
            return float(ep) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: _lr_mult(e + 1))

    best_score = float("inf")
    best_ep = 0
    best_ema = False
    best_state = deepcopy(model.state_dict())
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
            loss = loss_ch + 0.35 * loss_rt + 1.25 * loss_gr
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        sched.step()

        for is_ema, cand in ((False, model), (True, ema)):
            res = metrics(cand, *val_data, batch_size)
            score = res["chord_nll"] + 2.5 * res["groove_bce"]
            if score < best_score:
                best_score, best_ep, best_ema = score, ep, is_ema
                best_state = deepcopy(cand.state_dict())

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    model.load_state_dict(best_state)
    thresholds = calibrate_groove(model, val_data[0], val_data[2], val_data[3], batch_size)
    val_final = metrics(model, *val_data, batch_size, thresholds=thresholds, by_role=True)
    test_final = metrics(model, *test_data, batch_size, thresholds=thresholds, by_role=True)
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
            "use_slot_attn": True,
            "width": d_step,
            "conditioned": True,
            "groove_thresholds": thresholds,
            "state_dict": {k: v.cpu() for k, v in best_state.items()},
            "meta": {
                "seed": seed, "best_epoch": best_ep, "best_is_ema": best_ema,
                "val_chord_nll": round(val_final["chord_nll"], 4),
                "val_root_accuracy": round(val_final["root_accuracy"], 4),
                "val_groove_bce": round(val_final["groove_bce"], 4),
                "val_groove_calibrated_f1": round(val_final["groove_calibrated_f1"], 4),
            },
        }
        torch.save(blob, save_path)
        ckpt_sha = sha256_file(save_path)

    return {
        "seed": seed, "parameters": n_params, "epochs": epochs, "best_epoch": best_ep, "best_is_ema": best_ema,
        "elapsed_s": round(elapsed, 2), "peak_vram_mb": round(peak_mb, 1), "groove_thresholds": thresholds,
        "val": val_final, "test_internal": test_final,
        "test_pitch_shifted_root": round(test_shifted["root_accuracy"], 4),
        "test_no_melody_root": round(test_nomel["root_accuracy"], 4),
        "checkpoint": str(save_path) if save_path else None, "checkpoint_sha256": ckpt_sha,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # C12 equivariance verify with use_slot_attn=True
    torch.manual_seed(0)
    m_eq = BandPlannerV2(d_root=48, d_step=96, dropout=0.0, use_slot_attn=True).to(device).eval()
    x = torch.rand(4, 16, 20, device=device)
    x[..., :12] /= x[..., :12].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., 12:] = (x[..., 12:] > 0.6).float()
    st = torch.tensor([1, 2, 1, 2], device=device)
    c0, g0 = m_eq(x, st)
    mc, mg = 0.0, 0.0
    for sh in (1, 5, 7, 11):
        cs, gs = m_eq(transpose_pitch(x, sh), st)
        mc = max(mc, float((c0.unflatten(-1, (12, 3)).roll(sh, dims=-2).flatten(-2) - cs).abs().max().item()))
        mg = max(mg, float((g0 - gs).abs().max().item()))
    print(f"[BandPlannerV2b] C12 check: chord={mc:.2e} groove={mg:.2e}", flush=True)
    assert mc < 5e-4 and mg < 5e-4

    train_all, val_data, test_data = partitions(DATA_NPZ, None, device)
    train_data = tuple(v[train_all[3] != STYLES["unknown"]] for v in train_all)

    runs = {}
    for s in (42, 101, 202):
        ck = CKPT_DIR / f"band_planner_v2b_s{s}.pt"
        r = train_seed_v2b(train_data, val_data, test_data, device, seed=s, epochs=28, save_path=ck)
        runs[f"s{s}"] = r
        print(
            f"[BandPlannerV2b s={s}] ep={r['best_epoch']}(ema={r['best_is_ema']}) {r['elapsed_s']}s {r['peak_vram_mb']}MB | "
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
    best_seed = min((42, 101, 202), key=lambda s: runs[f"s{s}"]["val"]["chord_nll"] + 2.5 * runs[f"s{s}"]["val"]["groove_bce"])
    print(f"[BandPlannerV2b 3-seed summary]: {json.dumps(summary_3seed, indent=2)}", flush=True)
    print(f"[BandPlannerV2b best VAL seed]: s{best_seed} -> {runs[f's{best_seed}']['checkpoint']}", flush=True)

    rep = {
        "c12_verification": {"max_chord_equiv_diff": mc, "max_groove_invar_diff": mg},
        "runs_3seed": runs,
        "summary_3seed": summary_3seed,
        "selected_best_val_seed": best_seed,
        "selected_checkpoint": runs[f"s{best_seed}"]["checkpoint"],
        "selected_checkpoint_sha256": runs[f"s{best_seed}"]["checkpoint_sha256"],
    }
    (OUT_DIR / "band_planner_v2b_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[BandPlannerV2b] Saved report to {OUT_DIR / 'band_planner_v2b_report.json'}", flush=True)


if __name__ == "__main__":
    main()
