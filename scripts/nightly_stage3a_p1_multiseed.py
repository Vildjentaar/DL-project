"""Stage 3A Follow-up (arrangement_nightly_v1): Multi-seed (42, 101, 202) + LR-decay verification of
P1_anchor_v4loss (C12-equivariant phrase-boundary anchors with V4 unweighted CE + slot_mask_p=0.10)
and a stronger boundary loss weight (`chg_w=0.55`) to check if exact_chgF1 matches/exceeds V4 alongside
the +0.55pt VAL gain. Strictly uses POP909 train (698) and VAL_DEV/VAL_HOLD (43/43) — NEVER opens test or RWC-Pop!
"""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nightly_stage3a_harmony_gpu import (
    CKPT_DIR,
    N_PC_BLOCKS_V8,
    N_SCALARS_V8,
    OUT,
    V4_CKPT,
    V5_CACHE,
    VAL_SPLIT_JSON,
    collate_batch,
    compute_detailed_metrics,
    evaluate_model,
    extract_phrase_anchor_features,
    sha256_file,
)
from songgen.cover.lead_harmony_v4 import (
    EquivariantLeadHarmonyNet,
    boundary_guided_rerank,
    load_v4_checkpoint,
    slice_feature_mode,
)


def train_p1_seed(
    run_name: str,
    train_items, train_feats, train_silent,
    val_dev_items, val_dev_feats, val_dev_silent,
    val_hold_items, val_hold_feats, val_hold_silent,
    val_all_items, val_all_feats, val_all_silent,
    device: torch.device,
    *,
    seed: int,
    chg_w: float = 0.55,
    rerank_cfg: dict | None = None,
) -> dict:
    """Two-stage schedule: 24 ep @ lr=1.5e-3 followed by 18 ep @ lr=3.5e-4 (resumable), EMA 0.985."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    arch_kwargs = {
        "n_pc_blocks": N_PC_BLOCKS_V8,
        "n_scalars": N_SCALARS_V8,
        "d_root": 64,
        "num_gru_layers": 2,
        "num_attn_layers": 1,
        "n_heads": 4,
        "dropout": 0.25,
        "decoupled_heads": False,
    }
    model = EquivariantLeadHarmonyNet(**arch_kwargs).to(device)
    ema = deepcopy(model).eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    best_score = -1.0
    best_epoch = 0
    best_state = None
    best_dev_m = None
    n_tr = len(train_items)
    total_ep = 0

    for stage_idx, (ep_n, lr) in enumerate([(24, 1.5e-3), (18, 3.5e-4)], 1):
        if stage_idx == 2 and best_state is not None:
            model.load_state_dict(best_state)
            ema.load_state_dict(best_state)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=lr * 0.05)
        for ep in range(1, ep_n + 1):
            total_ep += 1
            model.train()
            order = rng.permutation(n_tr)
            for st in range(0, n_tr, 16):
                idxs = order[st : st + 16]
                xt, yt, ychg, w_slot, chg_mask, pad_mask = collate_batch(
                    [train_items[j] for j in idxs],
                    [train_feats[j] for j in idxs],
                    [train_silent[j] for j in idxs],
                    rng,
                    slot_mask_p=0.10,
                    span_mask_p=0.0,
                    real_silent_w=1.0,
                    boundary_w=1.0,
                )
                xt = xt.to(device, non_blocking=True)
                yt = yt.to(device, non_blocking=True)
                ychg = ychg.to(device, non_blocking=True)
                w_slot = w_slot.to(device, non_blocking=True)
                chg_mask = chg_mask.to(device, non_blocking=True)
                pad_mask = pad_mask.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(xt, key_padding_mask=pad_mask)
                    ce_raw = F.cross_entropy(
                        out["chord24_logits"].transpose(1, 2), yt, ignore_index=-100, reduction="none", label_smoothing=0.03
                    )
                    ce_loss = (ce_raw * w_slot).sum() / w_slot.sum().clamp_min(1.0)
                    bce_raw = F.binary_cross_entropy_with_logits(out["change_logits"], ychg, reduction="none")
                    bce_loss = (bce_raw * chg_mask).sum() / chg_mask.sum().clamp_min(1.0)
                    loss = ce_loss + chg_w * bce_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.985).add_(pm, alpha=0.015)
            sched.step()

            if ep % 3 == 0 or ep == ep_n:
                dev_m = evaluate_model(ema, val_dev_items, val_dev_feats, val_dev_silent, device, rerank_cfg)
                score = dev_m["mm_macro"] + 0.10 * dev_m["exact_chgF1"]
                if score > best_score:
                    best_score = score
                    best_epoch = total_ep
                    best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                    best_dev_m = dev_m

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    ema.load_state_dict(best_state)
    val_hold_m = evaluate_model(ema, val_hold_items, val_hold_feats, val_hold_silent, device, rerank_cfg)
    val_all_m = evaluate_model(ema, val_all_items, val_all_feats, val_all_silent, device, rerank_cfg)

    ckpt_p = CKPT_DIR / f"{run_name}.pt"
    torch.save({
        "format": "lead_harmony_v8_phrase_anchor",
        "arch": "equivariant",
        "arch_kwargs": arch_kwargs,
        "rerank_cfg": rerank_cfg,
        "state_dict": best_state,
        "meta": {"run_name": run_name, "seed": seed, "best_epoch": best_epoch, "chg_w": chg_w},
    }, ckpt_p)

    return {
        "run_name": run_name,
        "seed": seed,
        "chg_w": chg_w,
        "best_epoch": best_epoch,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "val_dev": best_dev_m,
        "val_hold": val_hold_m,
        "val_all": val_all_m,
        "checkpoint": str(ckpt_p),
        "checkpoint_sha256": sha256_file(ckpt_p),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = torch.load(V5_CACHE, map_location="cpu", weights_only=False)
    train_items, val_items = cache["train"], cache["val"]
    val_split = json.loads(VAL_SPLIT_JSON.read_text(encoding="utf-8"))
    dev_ids = set(val_split["val_dev_piece_ids"])
    hold_ids = set(val_split["val_hold_piece_ids"])
    val_dev_idx = [i for i, it in enumerate(val_items) if it["piece_id"] in dev_ids]
    val_hold_idx = [i for i, it in enumerate(val_items) if it["piece_id"] in hold_ids]

    tr_f, tr_s = zip(*[extract_phrase_anchor_features(it)[:2] for it in train_items])
    va_f, va_s = zip(*[extract_phrase_anchor_features(it)[:2] for it in val_items])
    tr_f, tr_s, va_f, va_s = list(tr_f), list(tr_s), list(va_f), list(va_s)

    vd_it, vd_f, vd_s = [val_items[i] for i in val_dev_idx], [va_f[i] for i in val_dev_idx], [va_s[i] for i in val_dev_idx]
    vh_it, vh_f, vh_s = [val_items[i] for i in val_hold_idx], [va_f[i] for i in val_hold_idx], [va_s[i] for i in val_hold_idx]

    _, v4_blob = load_v4_checkpoint(V4_CKPT)
    v4_rcfg = v4_blob.get("rerank_cfg")

    runs = []
    for seed in (42, 101, 202):
        r = train_p1_seed(
            f"P1_anchor_chgw55_s{seed}",
            train_items, tr_f, tr_s,
            vd_it, vd_f, vd_s,
            vh_it, vh_f, vh_s,
            val_items, va_f, va_s,
            device, seed=seed, chg_w=0.55, rerank_cfg=v4_rcfg,
        )
        runs.append(r)
        print(f"  [P1_chgw55 s={seed}] {r['elapsed_s']}s ep={r['best_epoch']} | "
              f"DEV={r['val_dev']['mm_macro']} (chg={r['val_dev']['exact_chgF1']}, sil={r['val_dev']['silent_mm_micro']}) | "
              f"HOLD={r['val_hold']['mm_macro']} (chg={r['val_hold']['exact_chgF1']}, sil={r['val_hold']['silent_mm_micro']}) | "
              f"ALL={r['val_all']['mm_macro']} (chg={r['val_all']['exact_chgF1']})")

    summary = {
        "n_seeds": len(runs),
        "val_dev_mm_mean_std": [round(float(np.mean([r["val_dev"]["mm_macro"] for r in runs])), 4),
                                round(float(np.std([r["val_dev"]["mm_macro"] for r in runs])), 4)],
        "val_hold_mm_mean_std": [round(float(np.mean([r["val_hold"]["mm_macro"] for r in runs])), 4),
                                 round(float(np.std([r["val_hold"]["mm_macro"] for r in runs])), 4)],
        "val_all_mm_mean_std": [round(float(np.mean([r["val_all"]["mm_macro"] for r in runs])), 4),
                                round(float(np.std([r["val_all"]["mm_macro"] for r in runs])), 4)],
        "val_all_root_mean_std": [round(float(np.mean([r["val_all"]["root_macro"] for r in runs])), 4),
                                  round(float(np.std([r["val_all"]["root_macro"] for r in runs])), 4)],
        "val_all_sil_mean_std": [round(float(np.mean([r["val_all"]["silent_mm_micro"] for r in runs])), 4),
                                 round(float(np.std([r["val_all"]["silent_mm_micro"] for r in runs])), 4)],
        "val_all_chgF1_mean_std": [round(float(np.mean([r["val_all"]["exact_chgF1"] for r in runs])), 4),
                                   round(float(np.std([r["val_all"]["exact_chgF1"] for r in runs])), 4)],
        "runs": runs,
        "old_test_and_rwc_pop_touched": False,
    }
    (OUT / "stage3a_p1_multiseed_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[Stage 3A P1 Multi-Seed] Summary:", json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
