"""Train & evaluate LeadHarmonyV8CRF (C12-Equivariant Melodic Self-Similarity + Dynamic C12-Tied CRF) on RTX 5070.

STRICT PROTOCOL:
- Uses exact clean POP909 split: train=698, VAL_DEV=43, VAL_HOLD=43 (`val_internal_split.json`).
- Old 86 POP909 TEST and 61 RWC-Pop remain 100% CLOSED and UNTOUCHED during training/selection.
- Melody-only features (`v5_full`, 260d); zero bass, accompaniment, chord markers, or reference key.
- C12 pitch augmentation applied ONLY on train songs (shifting both melody features, gold chords, and OOF teacher logits!).
- Ablates Gold-Only CRF vs OOF-KD CRF strictly on VAL_DEV, then trains 3 seeds (42, 101, 202) of the winner,
  and evaluates on untouched VAL_HOLD + VAL_ALL (86 songs, 12,688 valid slots) vs V4 and V6 d64 OOF-KD!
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

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint, transpose_mode_features
from songgen.cover.lead_harmony_v5 import slice_v5_feature_mode, v5_mode_dims
from songgen.cover.lead_harmony_v8_crf import (
    LeadHarmonyV8CRFNet,
    save_v8_crf_checkpoint,
)
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import (
    OUT as V5_OUT,
    V4_CKPT,
    raw_logits_and_pchg,
    sha256_file,
)
from v5_stage2_solution_a_ablations import V5_CACHE_PT, apply_contiguous_span_mask
from v5_stage3_solution_b_and_multiseed import SEEDS, normalize_logp, paired_song_bootstrap
from v6_stage1_top3_and_sparse_subtypes import evaluate_top_k_and_slices
from v6_stage3_oof_distillation import OOF_CACHE_PT, STUDENT_FEATURE_MODE

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
OUT_DIR = ROOT / "outputs/arrangement_model_dev_v3/lead_harmony_v8_crf"
CKPT_DIR = OUT_DIR / "checkpoints"


def pad_batch_v8(
    songs: list[dict],
    indices: list[int],
    n_pc: int,
    device: torch.device,
    *,
    oof_lp24: list[np.ndarray] | None = None,
    oof_pchg: list[np.ndarray] | None = None,
    augment_c12: bool = False,
    span_mask_p: float = 0.0,
):
    xs, ys, cs, masks, sp_ms = [], [], [], [], []
    t_lps, t_pcs = [], []
    max_t = max(len(songs[i]["majmin"]) for i in indices)

    for i in indices:
        s = songs[i]
        xf = slice_v5_feature_mode(s["feats_v5"], STUDENT_FEATURE_MODE)
        x = torch.from_numpy(xf.astype(np.float32))
        y = torch.from_numpy(s["majmin"].astype(np.int64))
        c = torch.from_numpy(s["change_lbl"].astype(np.float32))
        sp = torch.from_numpy(s["sparse_mask"].astype(np.bool_))
        tlp = torch.from_numpy(oof_lp24[i].astype(np.float32)) if oof_lp24 is not None else None
        tpc = torch.from_numpy(oof_pchg[i].astype(np.float32)) if oof_pchg is not None else None

        if augment_c12:
            sh = int(np.random.randint(0, 12))
            if sh != 0:
                x = transpose_mode_features(x, sh, n_pc)
                # y is 0..35? Check! Wait: in v5_cache, s["majmin"] is 36-class (root*3 + q, q in {0,1}, -100 invalid)!
                # Convert to 24-class (root*2 + q) cleanly!
                y24 = torch.where(y >= 0, (y // 3) * 2 + (y % 3), y)
                y24 = torch.where(y24 >= 0, ((y24 // 2 + sh) % 12) * 2 + (y24 % 2), y24)
                y = y24
                if tlp is not None:
                    tlp = tlp.view(-1, 12, 2).roll(sh, dims=1).reshape(-1, 24)
            else:
                y = torch.where(y >= 0, (y // 3) * 2 + (y % 3), y)
        else:
            y = torch.where(y >= 0, (y // 3) * 2 + (y % 3), y)

        T = len(y)
        pad = max_t - T
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
            y = F.pad(y, (0, pad), value=-100)
            c = F.pad(c, (0, pad), value=-1.0)
            sp = F.pad(sp, (0, pad), value=False)
            if tlp is not None:
                tlp = F.pad(tlp, (0, 0, 0, pad), value=0.0)
                tpc = F.pad(tpc, (0, pad), value=0.0)
        m = torch.zeros(max_t, dtype=torch.bool)
        m[:T] = True
        xs.append(x)
        ys.append(y)
        cs.append(c)
        masks.append(m)
        sp_ms.append(sp)
        if tlp is not None:
            t_lps.append(tlp)
            t_pcs.append(tpc)

    xb = torch.stack(xs).to(device)
    mb = torch.stack(masks).to(device)
    if span_mask_p > 0.0:
        xb = apply_contiguous_span_mask(xb, ~mb, STUDENT_FEATURE_MODE, span_mask_p)
    batch = {
        "x": xb,
        "y24": torch.stack(ys).to(device),
        "c": torch.stack(cs).to(device),
        "mask": mb,
        "sparse": torch.stack(sp_ms).to(device),
    }
    if t_lps:
        batch["oof_lp24"] = torch.stack(t_lps).to(device)
        batch["oof_pchg"] = torch.stack(t_pcs).to(device)
    return batch


@torch.inference_mode()
def verify_v8_c12_equivariance(device: torch.device) -> dict:
    n_pc, n_sc = v5_mode_dims(STUDENT_FEATURE_MODE)
    torch.manual_seed(0)
    m = LeadHarmonyV8CRFNet(n_pc, n_sc, d_root=64, num_gru_layers=2, num_attn_layers=2, n_heads=4, dropout=0.0).to(device).eval()
    x = torch.rand(2, 24, 12 * n_pc + n_sc, device=device)
    out0 = m(x)
    em0, gt0 = out0["chord24_logits"], out0["crf_gates"]
    mg0 = m.crf.forward_backward_marginals(em0, gt0)
    vit0 = m.crf.viterbi_decode(em0, gt0)
    max_em, max_mg, vit_exact = 0.0, 0.0, True
    for sh in (1, 5, 7, 11):
        xs = transpose_mode_features(x, sh, n_pc)
        outs = m(xs)
        ems, gts = outs["chord24_logits"], outs["crf_gates"]
        mgs = m.crf.forward_backward_marginals(ems, gts)
        vits = m.crf.viterbi_decode(ems, gts)
        em0_r = em0.view(2, 24, 12, 2).roll(sh, dims=2).reshape(2, 24, 24)
        mg0_r = mg0.view(2, 24, 12, 2).roll(sh, dims=2).reshape(2, 24, 24)
        vit0_r = ((vit0 // 2 + sh) % 12) * 2 + (vit0 % 2)
        max_em = max(max_em, float((em0_r - ems).abs().max().item()))
        max_mg = max(max_mg, float((mg0_r - mgs).abs().max().item()))
        if not torch.equal(vit0_r, vits):
            vit_exact = False
    return {"max_emission_diff": max_em, "max_marginal_diff": max_mg, "viterbi_exact": vit_exact}


@torch.inference_mode()
def infer_v8_fast_viterbi(model: LeadHarmonyV8CRFNet, songs: list[dict], device: torch.device) -> list[np.ndarray]:
    """Fast batched Viterbi-only inference for epoch selection (skips forward-backward)."""
    model.eval()
    paths = [None] * len(songs)
    # Process in length-sorted batches of 16
    order = sorted(range(len(songs)), key=lambda i: len(songs[i]["majmin"]))
    for b0 in range(0, len(order), 16):
        b_idx = order[b0 : b0 + 16]
        lens = [len(songs[i]["majmin"]) for i in b_idx]
        max_t = max(lens)
        xs = []
        masks = torch.zeros((len(b_idx), max_t), dtype=torch.bool)
        for k, (i, L) in enumerate(zip(b_idx, lens)):
            xf = torch.from_numpy(slice_v5_feature_mode(songs[i]["feats_v5"], STUDENT_FEATURE_MODE).astype(np.float32))
            if L < max_t:
                xf = F.pad(xf, (0, 0, 0, max_t - L))
            xs.append(xf)
            masks[k, :L] = True
        xb = torch.stack(xs).to(device)
        mb = masks.to(device)
        out = model(xb, key_padding_mask=~mb)
        vit = model.crf.viterbi_decode(out["chord24_logits"], out["crf_gates"], mb).cpu().numpy()
        for k, (i, L) in enumerate(zip(b_idx, lens)):
            paths[i] = vit[k, :L]
    return paths


@torch.inference_mode()
def infer_v8(model: LeadHarmonyV8CRFNet, songs: list[dict], device: torch.device):
    model.eval()
    vit_paths, marg_lps, pchgs = [], [], []
    for s in songs:
        xf = slice_v5_feature_mode(s["feats_v5"], STUDENT_FEATURE_MODE)
        x = torch.from_numpy(xf.astype(np.float32)).unsqueeze(0).to(device)
        out = model(x)
        em, gt = out["chord24_logits"], out["crf_gates"]
        vit = model.crf.viterbi_decode(em, gt)[0].cpu().numpy()
        mg = model.crf.forward_backward_marginals(em, gt)[0].cpu().numpy()
        pc = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
        vit_paths.append(vit)
        marg_lps.append(mg)
        pchgs.append(pc)
    return vit_paths, marg_lps, pchgs


def eval_v8_preds(songs: list[dict], vit_paths: list[np.ndarray], marg_lps: list[np.ndarray], pchgs: list[np.ndarray]) -> dict:
    p36 = [chord24_to_36(p) for p in vit_paths]
    det = eval_val_detailed(songs, p36)
    topk = evaluate_top_k_and_slices(songs, marg_lps, pchgs)
    # Also compute marginal NLL & ECE on valid slots
    nlls, confs, corrs = [], [], []
    for s, mg in zip(songs, marg_lps):
        y36 = s["majmin"]
        vm = y36 >= 0
        if not vm.any():
            continue
        y24 = (y36[vm] // 3) * 2 + (y36[vm] % 3)
        lp = mg[vm]
        probs = np.exp(lp)
        nlls.append(-lp[np.arange(len(y24)), y24])
        confs.append(probs.max(axis=-1))
        corrs.append((lp.argmax(axis=-1) == y24).astype(np.float32))
    nll_all = float(np.concatenate(nlls).mean())
    c_all = np.concatenate(confs)
    r_all = np.concatenate(corrs)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_b = (c_all >= b0) & (c_all < b1 if b1 < 1.0 else c_all <= b1)
        if in_b.any():
            ece += float(in_b.mean()) * abs(float(r_all[in_b].mean()) - float(c_all[in_b].mean()))
    return {
        "n_songs": len(songs),
        "valid_slots": int(sum(int((s["majmin"] >= 0).sum()) for s in songs)),
        "mm_macro": round(float(det["mm_macro"]), 4),
        "mm_micro": round(float(det["mm_micro"]), 4),
        "root_macro": round(float(det["root_macro"]), 4),
        "exact_chgF1": round(float(det["exact_chg_f1"]), 4),
        "tol1_chgF1": round(float(det["tol1_chg_f1"]), 4),
        "chg_FA": int(det["false_alarms"]),
        "chg_Miss": int(det["missed_changes"]),
        "top1_marg": round(float(topk["slices"]["all"]["top1_micro"]), 4),
        "top2_marg": round(float(topk["slices"]["all"]["top2_micro"]), 4),
        "top3_marg": round(float(topk["slices"]["all"]["top3_micro"]), 4),
        "sparse_viterbi": round(float(np.mean([
            ((chord24_to_36(p) == s["majmin"])[(s["majmin"] >= 0) & s["sparse_mask"]]).mean()
            for s, p in zip(songs, vit_paths) if ((s["majmin"] >= 0) & s["sparse_mask"]).any()
        ])), 4),
        "sparse_micro": round(float(
            sum(int(((chord24_to_36(p) == s["majmin"]) & (s["majmin"] >= 0) & s["sparse_mask"]).sum()) for s, p in zip(songs, vit_paths))
            / max(1, sum(int(((s["majmin"] >= 0) & s["sparse_mask"]).sum()) for s in songs))
        ), 4),
        "dense_micro": round(float(
            sum(int(((chord24_to_36(p) == s["majmin"]) & (s["majmin"] >= 0) & (~s["sparse_mask"])).sum()) for s, p in zip(songs, vit_paths))
            / max(1, sum(int(((s["majmin"] >= 0) & (~s["sparse_mask"])).sum()) for s in songs))
        ), 4),
        "nll_marg": round(nll_all, 4),
        "ece_marg": round(float(ece), 4),
    }


def train_v8_run(
    run_name: str,
    train_songs: list[dict],
    val_songs: list[dict],
    dev_idx: list[int],
    hold_idx: list[int],
    device: torch.device,
    *,
    oof_lp24: list[np.ndarray] | None = None,
    oof_pchg: list[np.ndarray] | None = None,
    seed: int = 42,
    epochs: int = 36,
    batch_size: int = 24,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    d_root: int = 64,
    num_attn_layers: int = 2,
    dropout: float = 0.30,
    alpha_kd: float = 0.40,
    kd_temp: float = 1.5,
    chg_kd_w: float = 0.25,
    crf_w: float = 1.0,
    frame_ce_w: float = 0.25,
    boundary_w: float = 0.30,
    sparse_loss_w: float = 1.30,
    span_mask_p: float = 0.12,
    ema_decay: float = 0.985,
    patience: int = 10,
    save_path: Path | None = None,
) -> tuple[dict, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    n_pc, n_sc = v5_mode_dims(STUDENT_FEATURE_MODE)
    arch_kw = {
        "n_pc_blocks": n_pc,
        "n_scalars": n_sc,
        "d_root": d_root,
        "num_gru_layers": 2,
        "num_attn_layers": num_attn_layers,
        "n_heads": 4,
        "dropout": dropout,
    }
    model = LeadHarmonyV8CRFNet(**arch_kw).to(device)
    ema = deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = min(4, max(1, epochs // 10))

    def _lr_mult(ep: int) -> float:
        if ep <= warmup:
            return float(ep) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: _lr_mult(e + 1))

    pos_c = sum(float((s["change_lbl"] == 1.0).sum()) for s in train_songs)
    neg_c = sum(float((s["change_lbl"] == 0.0).sum()) for s in train_songs)
    pos_w = torch.tensor([min(3.0, max(0.5, neg_c / max(1.0, pos_c)))], device=device)

    val_dev_songs = [val_songs[i] for i in dev_idx]
    val_hold_songs = [val_songs[i] for i in hold_idx]
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    best_sel = -1.0
    best_ep = 0
    best_ema = False
    no_imp = 0
    best_state = deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # Length-bucketed mini-batching (reduces padding & CRF loop steps by ~2.5x with randomized bucket order!)
        noisy_lens = [(len(train_songs[i]["majmin"]) + int(np.random.randint(-20, 21)), i) for i in range(len(train_songs))]
        noisy_lens.sort()
        buckets = [ [i for _, i in noisy_lens[b0 : b0 + batch_size]] for b0 in range(0, len(noisy_lens), batch_size) ]
        np.random.shuffle(buckets)
        for b_idx in buckets:
            batch = pad_batch_v8(
                train_songs, b_idx, n_pc, device,
                oof_lp24=oof_lp24, oof_pchg=oof_pchg,
                augment_c12=True, span_mask_p=span_mask_p,
            )
            opt.zero_grad(set_to_none=True)
            kpm = ~batch["mask"]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(batch["x"], key_padding_mask=kpm)

            em = out["chord24_logits"].float()
            gt = out["crf_gates"].float()
            chg_l = out["change_logits"].float()

            y24 = batch["y24"]
            obs = (y24 >= 0) & batch["mask"]
            sw = torch.where(batch["sparse"], torch.full_like(chg_l, sparse_loss_w), torch.ones_like(chg_l))

            # 1. Exact partial-label dynamic C12-CRF NLL
            loss_crf = model.crf.nll_loss(em, y24, gt, batch["mask"], slot_weights=sw)

            # 2. Framewise CE (keeps emissions sharp)
            ce_raw = F.cross_entropy(em.reshape(-1, 24), y24.reshape(-1), ignore_index=-100, reduction="none").view_as(y24)
            loss_ce = (ce_raw * sw * obs.float()).sum() / (sw * obs.float()).sum().clamp_min(1.0)

            # 3. Boundary BCE
            c_mask = (batch["c"] >= 0.0) & batch["mask"]
            bce_raw = F.binary_cross_entropy_with_logits(chg_l, batch["c"].clamp_min(0.0), pos_weight=pos_w, reduction="none")
            loss_b = (bce_raw * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)

            loss = crf_w * loss_crf + frame_ce_w * loss_ce + boundary_w * loss_b

            # 4. Optional OOF-KD from 3-fold group-disjoint V5 ensemble teacher
            if oof_lp24 is not None and alpha_kd > 0.0:
                t_lp = batch["oof_lp24"].float()
                t_p = F.softmax(t_lp / kd_temp, dim=-1)
                s_lp = F.log_softmax(em / kd_temp, dim=-1)
                kl = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * (kd_temp * kd_temp)
                loss_kd = (kl * sw * batch["mask"].float()).sum() / (sw * batch["mask"].float()).sum().clamp_min(1.0)
                loss = loss + alpha_kd * loss_kd
                if chg_kd_w > 0.0:
                    t_pc = batch["oof_pchg"].float().clamp(1e-4, 1.0 - 1e-4)
                    chg_kl = F.binary_cross_entropy_with_logits(chg_l, t_pc, reduction="none")
                    loss = loss + chg_kd_w * (chg_kl * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        sched.step()

        # Select strictly on VAL_DEV every 2 epochs (or final epoch) using fast batched Viterbi
        if ep % 2 != 0 and ep != epochs:
            continue
        improved = False
        for is_ema, cand in ((False, model), (True, ema)):
            vp = infer_v8_fast_viterbi(cand, val_dev_songs, device)
            det = eval_val_detailed(val_dev_songs, [chord24_to_36(p) for p in vp])
            sel = float(det["mm_macro"]) + 0.25 * float(det["exact_chg_f1"])
            if sel > best_sel:
                best_sel = sel
                best_ep = ep
                best_ema = is_ema
                best_state = deepcopy(cand.state_dict())
                improved = True
        if improved:
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= (patience // 2):
                break

    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    model.load_state_dict(best_state)
    vp_all, ml_all, pc_all = infer_v8(model, val_songs, device)
    ev_all = eval_v8_preds(val_songs, vp_all, ml_all, pc_all)
    ev_dev = eval_v8_preds(val_dev_songs, [vp_all[i] for i in dev_idx], [ml_all[i] for i in dev_idx], [pc_all[i] for i in dev_idx])
    ev_hold = eval_v8_preds(val_hold_songs, [vp_all[i] for i in hold_idx], [ml_all[i] for i in hold_idx], [pc_all[i] for i in hold_idx])

    ckpt_sha = None
    if save_path is not None:
        save_v8_crf_checkpoint(
            save_path, model, feature_mode=STUDENT_FEATURE_MODE, arch_kwargs=arch_kw,
            meta={"run_name": run_name, "seed": seed, "best_epoch": best_ep, "best_ema": best_ema,
                  "val_dev": ev_dev, "val_hold": ev_hold, "val_all": ev_all},
        )
        ckpt_sha = sha256_file(save_path)

    # Extract top learned relative chord transitions for musical interpretability!
    tr = model.crf.trans_rel.detach().cpu().numpy()  # [12, 2, 2]
    q_nm = ("M", "m")
    top_trans = []
    for dr in range(12):
        for qi in range(2):
            for qj in range(2):
                top_trans.append((float(tr[dr, qi, qj]), f"Δ{dr}:{q_nm[qi]}->{q_nm[qj]}"))
    top_trans.sort(reverse=True)

    meta = {
        "run_name": run_name,
        "seed": seed,
        "parameters": n_params,
        "best_epoch": best_ep,
        "best_ema": best_ema,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "val_dev": ev_dev,
        "val_hold": ev_hold,
        "val_all": ev_all,
        "top_learned_c12_transitions": top_trans[:10],
        "checkpoint": str(save_path) if save_path else None,
        "checkpoint_sha256": ckpt_sha,
    }
    return meta, vp_all, ml_all, pc_all


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eq = verify_v8_c12_equivariance(device)
    print(f"[LeadHarmonyV8CRF] C12 check: {eq}", flush=True)
    assert eq["max_emission_diff"] < 5e-4 and eq["max_marginal_diff"] < 5e-4 and eq["viterbi_exact"]

    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    train_songs, val_songs = cache["train"], cache["val"]
    # NOTE: cache["test"] is NEVER accessed in this script!
    split_info = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    dev_set, hold_set = set(split_info["val_dev_piece_ids"]), set(split_info["val_hold_piece_ids"])
    dev_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in dev_set]
    hold_idx = [i for i, s in enumerate(val_songs) if s["piece_id"] in hold_set]

    oof_blob = torch.load(OOF_CACHE_PT, map_location="cpu", weights_only=False)
    oof_lp24, oof_pchg = oof_blob["oof_lp24"], oof_blob["oof_pchg"]
    assert len(oof_lp24) == len(train_songs)

    # Evaluate locked V4 control on exact same VAL_DEV / VAL_HOLD / VAL_ALL
    m_v4, b_v4 = load_v4_checkpoint(V4_CKPT)
    m_v4 = m_v4.to(device).eval()
    lgs_v4, pcs_v4 = raw_logits_and_pchg(m_v4, val_songs, b_v4["feature_mode"], device)
    lps_v4 = normalize_logp(lgs_v4)
    lcks_v4 = [boundary_guided_rerank(lp, pc, **DIRB_CFG) for lp, pc in zip(lps_v4, pcs_v4)]
    v4_all = eval_v8_preds(val_songs, lcks_v4, lps_v4, pcs_v4)
    v4_dev = eval_v8_preds([val_songs[i] for i in dev_idx], [lcks_v4[i] for i in dev_idx], [lps_v4[i] for i in dev_idx], [pcs_v4[i] for i in dev_idx])
    v4_hold = eval_v8_preds([val_songs[i] for i in hold_idx], [lcks_v4[i] for i in hold_idx], [lps_v4[i] for i in hold_idx], [pcs_v4[i] for i in hold_idx])
    v4_p36 = [chord24_to_36(p) for p in lcks_v4]
    print(f"[V4 Control] VAL_ALL: mm={v4_all['mm_macro']} chgF1={v4_all['exact_chgF1']} top3={v4_all['top3_marg']} sp={v4_all['sparse_micro']} nll={v4_all['nll_marg']} ece={v4_all['ece_marg']} | DEV={v4_dev['mm_macro']}/{v4_dev['exact_chgF1']} HOLD={v4_hold['mm_macro']}/{v4_hold['exact_chgF1']}", flush=True)

    # 1. Smoke test (3 epochs)
    smoke, _, _, _ = train_v8_run(
        "smoke_3ep", train_songs, val_songs, dev_idx, hold_idx, device,
        oof_lp24=oof_lp24, oof_pchg=oof_pchg, seed=42, epochs=3, save_path=None,
    )
    print(f"[Smoke 3ep] {smoke['elapsed_s']}s {smoke['peak_vram_mb']}MB DEV mm={smoke['val_dev']['mm_macro']} chgF1={smoke['val_dev']['exact_chgF1']}", flush=True)

    # 2. Ablation on VAL_DEV (seed=42): Gold-Only CRF vs OOF-KD CRF
    abl_gold, _, _, _ = train_v8_run(
        "Abl1_V8_CRF_gold_s42", train_songs, val_songs, dev_idx, hold_idx, device,
        oof_lp24=None, oof_pchg=None, seed=42, epochs=36, alpha_kd=0.0, chg_kd_w=0.0,
        save_path=CKPT_DIR / "Abl1_V8_CRF_gold_s42.pt",
    )
    print(f"[Abl1 Gold CRF] ep={abl_gold['best_epoch']} {abl_gold['elapsed_s']}s | DEV mm={abl_gold['val_dev']['mm_macro']} chg={abl_gold['val_dev']['exact_chgF1']} | HOLD mm={abl_gold['val_hold']['mm_macro']} chg={abl_gold['val_hold']['exact_chgF1']} | ALL mm={abl_gold['val_all']['mm_macro']} chg={abl_gold['val_all']['exact_chgF1']} top3={abl_gold['val_all']['top3_marg']} ece={abl_gold['val_all']['ece_marg']}", flush=True)

    abl_kd, vp_kd42, ml_kd42, pc_kd42 = train_v8_run(
        "Abl2_V8_CRF_OOF_KD_s42", train_songs, val_songs, dev_idx, hold_idx, device,
        oof_lp24=oof_lp24, oof_pchg=oof_pchg, seed=42, epochs=36, alpha_kd=0.40, kd_temp=1.5, chg_kd_w=0.25,
        save_path=CKPT_DIR / "V8_CRF_OOF_KD_s42.pt",
    )
    print(f"[Abl2 OOF-KD CRF] ep={abl_kd['best_epoch']} {abl_kd['elapsed_s']}s | DEV mm={abl_kd['val_dev']['mm_macro']} chg={abl_kd['val_dev']['exact_chgF1']} | HOLD mm={abl_kd['val_hold']['mm_macro']} chg={abl_kd['val_hold']['exact_chgF1']} | ALL mm={abl_kd['val_all']['mm_macro']} chg={abl_kd['val_all']['exact_chgF1']} top3={abl_kd['val_all']['top3_marg']} ece={abl_kd['val_all']['ece_marg']}", flush=True)

    # Pick winner strictly on VAL_DEV!
    sc_gold = abl_gold["val_dev"]["mm_macro"] + 0.25 * abl_gold["val_dev"]["exact_chgF1"]
    sc_kd = abl_kd["val_dev"]["mm_macro"] + 0.25 * abl_kd["val_dev"]["exact_chgF1"]
    use_kd = sc_kd >= sc_gold
    winner_tag = "V8_CRF_OOF_KD" if use_kd else "V8_CRF_gold"
    print(f"[VAL_DEV Selection] Winner = {winner_tag} (gold={sc_gold:.4f} vs kd={sc_kd:.4f})", flush=True)

    # 3. 3-Seed verification (42, 101, 202) of winner
    runs = {}
    all_vps, all_mls, all_pcs = {}, {}, {}
    if use_kd:
        runs["s42"] = abl_kd
        all_vps["s42"], all_mls["s42"], all_pcs["s42"] = vp_kd42, ml_kd42, pc_kd42
    else:
        runs["s42"] = abl_gold
        m42 = LeadHarmonyV8CRFNet(v5_mode_dims(STUDENT_FEATURE_MODE)[0], v5_mode_dims(STUDENT_FEATURE_MODE)[1], d_root=64, num_gru_layers=2, num_attn_layers=2, n_heads=4, dropout=0.0).to(device)
        m42.load_state_dict(torch.load(CKPT_DIR / "Abl1_V8_CRF_gold_s42.pt", map_location=device, weights_only=True)["state_dict"])
        all_vps["s42"], all_mls["s42"], all_pcs["s42"] = infer_v8(m42, val_songs, device)

    for s in (101, 202):
        ck = CKPT_DIR / f"{winner_tag}_s{s}.pt"
        meta, vp, ml, pc = train_v8_run(
            f"{winner_tag}_s{s}", train_songs, val_songs, dev_idx, hold_idx, device,
            oof_lp24=(oof_lp24 if use_kd else None), oof_pchg=(oof_pchg if use_kd else None),
            seed=s, epochs=36, alpha_kd=(0.40 if use_kd else 0.0), kd_temp=1.5, chg_kd_w=(0.25 if use_kd else 0.0),
            save_path=ck,
        )
        runs[f"s{s}"] = meta
        all_vps[f"s{s}"], all_mls[f"s{s}"], all_pcs[f"s{s}"] = vp, ml, pc
        print(f"[{winner_tag} s={s}] ep={meta['best_epoch']} {meta['elapsed_s']}s | DEV mm={meta['val_dev']['mm_macro']} chg={meta['val_dev']['exact_chgF1']} | HOLD mm={meta['val_hold']['mm_macro']} chg={meta['val_hold']['exact_chgF1']} | ALL mm={meta['val_all']['mm_macro']} chg={meta['val_all']['exact_chgF1']} top3={meta['val_all']['top3_marg']} ece={meta['val_all']['ece_marg']}", flush=True)

    # Paired bootstrap vs V4 for each seed on VAL_ALL
    for s in SEEDS:
        boot = paired_song_bootstrap(val_songs, v4_p36, [chord24_to_36(p) for p in all_vps[f"s{s}"]], n_boot=1000, seed=42)
        runs[f"s{s}"]["bootstrap_vs_v4_val_all"] = boot

    # 3-seed marginal ensemble on VAL_ALL (average forward-backward marginal logp + average p_change -> boundary rerank)
    ens_lps = [np.log(np.mean([np.exp(all_mls[f"s{s}"][i]) for s in SEEDS], axis=0).clip(1e-12)) for i in range(len(val_songs))]
    ens_pcs = [np.mean([all_pcs[f"s{s}"][i] for s in SEEDS], axis=0) for i in range(len(val_songs))]
    ens_paths = [lp.argmax(axis=-1) for lp in ens_lps]
    ens_all = eval_v8_preds(val_songs, ens_paths, ens_lps, ens_pcs)
    ens_hold = eval_v8_preds([val_songs[i] for i in hold_idx], [ens_paths[i] for i in hold_idx], [ens_lps[i] for i in hold_idx], [ens_pcs[i] for i in hold_idx])
    ens_boot = paired_song_bootstrap(val_songs, v4_p36, [chord24_to_36(p) for p in ens_paths], n_boot=1000, seed=42)

    def _ms(vals):
        return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]

    summary_3seed = {
        "winner_tag": winner_tag,
        "val_all_mm_macro": _ms([runs[f"s{s}"]["val_all"]["mm_macro"] for s in SEEDS]),
        "val_all_exact_chgF1": _ms([runs[f"s{s}"]["val_all"]["exact_chgF1"] for s in SEEDS]),
        "val_all_top3": _ms([runs[f"s{s}"]["val_all"]["top3_marg"] for s in SEEDS]),
        "val_all_sparse": _ms([runs[f"s{s}"]["val_all"]["sparse_micro"] for s in SEEDS]),
        "val_all_nll": _ms([runs[f"s{s}"]["val_all"]["nll_marg"] for s in SEEDS]),
        "val_all_ece": _ms([runs[f"s{s}"]["val_all"]["ece_marg"] for s in SEEDS]),
        "val_hold_mm_macro": _ms([runs[f"s{s}"]["val_hold"]["mm_macro"] for s in SEEDS]),
        "val_hold_exact_chgF1": _ms([runs[f"s{s}"]["val_hold"]["exact_chgF1"] for s in SEEDS]),
        "all_3_seeds_beat_V4_mm": all(runs[f"s{s}"]["val_all"]["mm_macro"] > v4_all["mm_macro"] for s in SEEDS),
        "all_3_seeds_beat_V4_chgF1": all(runs[f"s{s}"]["val_all"]["exact_chgF1"] >= v4_all["exact_chgF1"] for s in SEEDS),
    }
    best_dev_seed = max(SEEDS, key=lambda s: runs[f"s{s}"]["val_dev"]["mm_macro"] + 0.25 * runs[f"s{s}"]["val_dev"]["exact_chgF1"])
    print(f"[LeadHarmonyV8CRF 3-seed summary]: {json.dumps(summary_3seed, indent=2)}", flush=True)
    print(f"[LeadHarmonyV8CRF 3-seed ensemble] VAL_ALL: {ens_all} | boot vs V4: {ens_boot}", flush=True)
    print(f"[Selected best VAL_DEV seed]: s{best_dev_seed} -> {runs[f's{best_dev_seed}']['checkpoint']}", flush=True)

    rep = {
        "c12_verification": eq,
        "old_test_and_rwc_pop_touched": False,
        "v4_control": {"val_dev": v4_dev, "val_hold": v4_hold, "val_all": v4_all},
        "smoke": smoke,
        "ablation_gold_crf": abl_gold,
        "ablation_oof_kd_crf": abl_kd,
        "selected_winner_tag": winner_tag,
        "runs_3seed": runs,
        "summary_3seed": summary_3seed,
        "ensemble_3seed": {"val_all": ens_all, "val_hold": ens_hold, "bootstrap_vs_v4_val_all": ens_boot},
        "selected_best_dev_seed": best_dev_seed,
        "selected_checkpoint": runs[f"s{best_dev_seed}"]["checkpoint"],
        "selected_checkpoint_sha256": runs[f"s{best_dev_seed}"]["checkpoint_sha256"],
    }
    (OUT_DIR / "lead_harmony_v8_crf_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[LeadHarmonyV8CRF] Saved report to {OUT_DIR / 'lead_harmony_v8_crf_report.json'}", flush=True)


if __name__ == "__main__":
    main()
