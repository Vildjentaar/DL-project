"""Stage 3A (arrangement_nightly_v1):
1. Synthetic V4 vs V4+V7 opt-in CLI & cover preservation verification (classification vs cover preservation separate).
2. Focused RTX 5070 GPU experiment: C12-equivariant Phrase-Boundary Anchor features on EquivariantLeadHarmonyNet
   with strict ablation separating real silence focus vs tagged synthetic span masking.
   - Uses ONLY POP909 train (698) and val (86: 43 VAL_DEV / 43 VAL_HOLD).
   - NEVER opens POP909 old test (86) or RWC-Pop!
   - Checkpoint-resumable extension + 2nd seed (101) ONLY if validation root+maj/min improves while preserving chgF1.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mido import Message, MetaMessage, MidiFile, MidiTrack

from songgen.cover import band_cover
from songgen.cover.band_plan import STEPS
from songgen.cover.character import source_harmony
from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import (
    EquivariantLeadHarmonyNet,
    boundary_guided_rerank,
    load_v4_checkpoint,
    predict_v4_harmony_36,
    save_v4_checkpoint,
    slice_feature_mode,
    transpose_mode_features,
)
from songgen.cover.pilot_data import read_parts
from songgen.cover.silent_reranker_v7 import (
    compute_lead_slot_activity_and_silent_bars,
    load_silent_reranker_checkpoint,
    predict_v4_with_v7_harmony_36,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
V4_CKPT = ROOT / "outputs/arrangement_lead_harmony_v4/lead_harmony_v4.pt"
V7_AUX_CKPT = ROOT / "outputs/arrangement_lead_harmony_v7/checkpoints/V7_rank_plus_change_aux_s42.pt"
V7_RANK_CKPT = ROOT / "outputs/arrangement_lead_harmony_v7/checkpoints/V7_rank_only_s42.pt"
PLANNER_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
V5_CACHE = ROOT / "outputs/arrangement_lead_harmony_v5/pop909_v5_features_cache.pt"
VAL_SPLIT_JSON = ROOT / "outputs/arrangement_lead_harmony_v5/val_inner_split.json"

OUT = ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony"
CKPT_DIR = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# 11 V4 PC blocks + 4 new phrase-anchor PC blocks = 15 PC blocks (180d)
# 24 V4 scalars + 7 new phrase-boundary scalars = 31 scalars -> 211d total
N_PC_BLOCKS_V8 = 15
N_SCALARS_V8 = 31
V8_DIM = N_PC_BLOCKS_V8 * 12 + N_SCALARS_V8  # 211


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_phrase_anchor_features(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build [T, 211] C12-equivariant phrase-boundary anchor features strictly from melody (`lead`).

    Returns `(feats_211, silent_full_bar_mask, active_steps)`.
    """
    lead = item["lead"]
    bars = int(item["bars"])
    n_slots = int(item["n_slots"])
    v4 = item["feats_v4"]  # [T, 156]: [0:132] = 11 PC blocks, [132:156] = 24 scalars

    active_steps, silent_mask = compute_lead_slot_activity_and_silent_bars(lead, bars)
    raw_pc = np.zeros((n_slots, 12), dtype=np.float32)
    max_step = n_slots * STEPS
    for pos, pitch, dur in lead:
        if dur <= 0 or pos >= max_step or pos + dur <= 0:
            continue
        p0 = max(0, int(pos))
        p1 = min(max_step, int(pos + dur))
        pc = int(pitch) % 12
        for sl in range(p0 // STEPS, (p1 - 1) // STEPS + 1):
            ov = min(p1, (sl + 1) * STEPS) - max(p0, sl * STEPS)
            if ov > 0:
                raw_pc[sl, pc] += float(ov)

    def _norm(v: np.ndarray) -> np.ndarray:
        s = float(v.sum())
        return (v / s) if s > 1e-6 else np.zeros(12, dtype=np.float32)

    raw_norm = np.stack([_norm(raw_pc[t]) for t in range(n_slots)], axis=0)
    anchors = np.flatnonzero(active_steps > 1e-6)

    prev_act_pc = np.zeros((n_slots, 12), dtype=np.float32)
    next_act_pc = np.zeros((n_slots, 12), dtype=np.float32)
    prev_cad_pc = np.zeros((n_slots, 12), dtype=np.float32)
    next_ent_pc = np.zeros((n_slots, 12), dtype=np.float32)
    new_sc = np.zeros((n_slots, N_SCALARS_V8 - 24), dtype=np.float32)  # 7 scalars

    # Compute contiguous silent run lengths
    run_len = np.zeros(n_slots, dtype=np.float32)
    t = 0
    while t < n_slots:
        if not silent_mask[t]:
            t += 1
            continue
        s0 = t
        while t < n_slots and silent_mask[t]:
            t += 1
        run_len[s0:t] = float(t - s0)

    log_max = math.log1p(32.0)
    for t in range(n_slots):
        # Strictly preceding active slot (< t) and strictly following active slot (> t)
        pos_l = int(np.searchsorted(anchors, t, side="left")) - 1
        pos_r = int(np.searchsorted(anchors, t, side="right"))
        prev_a = int(anchors[pos_l]) if pos_l >= 0 else -1
        next_a = int(anchors[pos_r]) if pos_r < len(anchors) else -1

        d_prev = float(t - prev_a) if prev_a >= 0 else 32.0
        d_next = float(next_a - t) if next_a >= 0 else 32.0

        if prev_a >= 0:
            prev_act_pc[t] = raw_norm[prev_a]
            lo = max(0, prev_a - 3)
            prev_cad_pc[t] = _norm(raw_pc[lo : prev_a + 1].sum(axis=0))
        if next_a >= 0:
            next_act_pc[t] = raw_norm[next_a]
            hi = min(n_slots, next_a + 4)
            next_ent_pc[t] = _norm(raw_pc[next_a:hi].sum(axis=0))

        new_sc[t, 0] = math.log1p(min(32.0, d_prev)) / log_max
        new_sc[t, 1] = math.log1p(min(32.0, d_next)) / log_max
        new_sc[t, 2] = math.exp(-d_prev / 4.0) if prev_a >= 0 else 0.0
        new_sc[t, 3] = math.exp(-d_next / 4.0) if next_a >= 0 else 0.0
        new_sc[t, 4] = 1.0 if silent_mask[t] else 0.0
        new_sc[t, 5] = min(1.0, run_len[t] / 16.0)
        new_sc[t, 6] = 0.0  # is_synth_span_masked (strictly 0 at inference)

    feats = np.concatenate(
        [v4[:, :132], prev_act_pc, next_act_pc, prev_cad_pc, next_ent_pc, v4[:, 132:156], new_sc],
        axis=-1,
    ).astype(np.float32)
    assert feats.shape == (n_slots, V8_DIM)
    return feats, silent_mask, active_steps


def compute_detailed_metrics(
    items: list[dict],
    preds24: list[np.ndarray],
    silent_masks: list[np.ndarray],
) -> dict:
    """Evaluate root, root+maj/min (macro/micro), silent/active slices, exact/tol chgF1, FA/Miss, early/late."""
    song_mm, song_root = [], []
    tot_valid = tot_mm = tot_root = 0
    sil_valid = sil_mm = sil_root = 0
    act_valid = act_mm = act_root = 0
    chg_tp = chg_fp = chg_fn = 0
    early_1 = late_1 = 0
    tol_tp = tol_fp = tol_fn = 0

    for item, p24, smask in zip(items, preds24, silent_masks):
        roots = item["roots"]
        mm = item["majmin"]
        valid = (roots >= 0) & (mm >= 0) & ((mm % 3) < 2)
        g24 = np.where(valid, (mm // 3) * 2 + (mm % 3), -1)
        p_root = p24 // 2

        v_idx = np.flatnonzero(valid)
        if len(v_idx) > 0:
            ok_mm = (p24[v_idx] == g24[v_idx])
            ok_r = (p_root[v_idx] == roots[v_idx])
            song_mm.append(float(ok_mm.mean()))
            song_root.append(float(ok_r.mean()))
            tot_valid += len(v_idx)
            tot_mm += int(ok_mm.sum())
            tot_root += int(ok_r.sum())

            sv = valid & smask
            av = valid & (~smask)
            if sv.any():
                sil_valid += int(sv.sum())
                sil_mm += int((p24[sv] == g24[sv]).sum())
                sil_root += int((p_root[sv] == roots[sv]).sum())
            if av.any():
                act_valid += int(av.sum())
                act_mm += int((p24[av] == g24[av]).sum())
                act_root += int((p_root[av] == roots[av]).sum())

        # Chord transitions on valid consecutive pairs
        gold_chgs = set()
        pred_chgs = set()
        for t in range(1, len(g24)):
            if valid[t] and valid[t - 1]:
                if g24[t] != g24[t - 1]:
                    gold_chgs.add(t)
                if p24[t] != p24[t - 1]:
                    pred_chgs.add(t)
        chg_tp += len(gold_chgs & pred_chgs)
        chg_fp += len(pred_chgs - gold_chgs)
        chg_fn += len(gold_chgs - pred_chgs)

        # Early / late by 1 slot
        unmatched_p = pred_chgs - gold_chgs
        unmatched_g = gold_chgs - pred_chgs
        for t in unmatched_p:
            if (t + 1) in unmatched_g:
                early_1 += 1
            elif (t - 1) in unmatched_g:
                late_1 += 1

        # 1-slot tolerant F1
        matched_g = set()
        t_tp = 0
        for p in sorted(pred_chgs):
            for cand in (p, p - 1, p + 1):
                if cand in gold_chgs and cand not in matched_g:
                    matched_g.add(cand)
                    t_tp += 1
                    break
        tol_tp += t_tp
        tol_fp += len(pred_chgs) - t_tp
        tol_fn += len(gold_chgs) - t_tp

    exact_f1 = (2 * chg_tp / (2 * chg_tp + chg_fp + chg_fn)) if (2 * chg_tp + chg_fp + chg_fn) else 0.0
    tol_f1 = (2 * tol_tp / (2 * tol_tp + tol_fp + tol_fn)) if (2 * tol_tp + tol_fp + tol_fn) else 0.0
    return {
        "n_songs": len(items),
        "valid_slots": tot_valid,
        "mm_macro": round(float(np.mean(song_mm)), 4),
        "mm_micro": round(tot_mm / max(1, tot_valid), 4),
        "root_macro": round(float(np.mean(song_root)), 4),
        "root_micro": round(tot_root / max(1, tot_valid), 4),
        "wrong_root_slots": int(tot_valid - tot_root),
        "right_root_wrong_qual_slots": int(tot_root - tot_mm),
        "silent_valid_slots": sil_valid,
        "silent_mm_micro": round(sil_mm / max(1, sil_valid), 4),
        "silent_root_micro": round(sil_root / max(1, sil_valid), 4),
        "active_valid_slots": act_valid,
        "active_mm_micro": round(act_mm / max(1, act_valid), 4),
        "active_root_micro": round(act_root / max(1, act_valid), 4),
        "exact_chgF1": round(exact_f1, 4),
        "tol1_chgF1": round(tol_f1, 4),
        "chg_FA": chg_fp,
        "chg_Miss": chg_fn,
        "early_1slot": early_1,
        "late_1slot": late_1,
    }


def run_synthetic_v4_v7_verification() -> dict:
    """Verify V4 vs V4+V7 opt-in CLI on synthetic 16-bar melody (classification vs cover chord preservation)."""
    syn_dir = OUT / "synthetic_v4_v7_check"
    syn_dir.mkdir(parents=True, exist_ok=True)
    # 16 bars, 32 half-bar slots:
    # Bars 1-4: C - G - Am - F (active)
    # Bars 5-6: full-bar silence (slots 8..11) -> genuine sparse_empty_full_bar!
    # Bars 7-8: C - G, with bar 8 last note carrying 4 steps INTO bar 9 (bar 9 = carryover, NOT silent!)
    # Bars 10-12: Am - F - G (active)
    # Bars 13-14: full-bar silence (slots 24..27)
    # Bars 15-16: F - C (active)
    gold_chords_bar = [
        (0, 0), (7, 0), (9, 1), (5, 0),   # 1-4
        (0, 0), (7, 0),                    # 5-6 (silent)
        (0, 0), (7, 0),                    # 7-8
        (9, 1),                            # 9 (carryover)
        (9, 1), (5, 0), (7, 0),            # 10-12
        (9, 1), (5, 0),                    # 13-14 (silent)
        (5, 0), (0, 0),                    # 15-16
    ]
    gold24 = np.array([r * 2 + q for r, q in gold_chords_bar for _ in range(2)], dtype=np.int64)
    lead = [
        # Bar 1 C
        (0, 60, 4), (4, 64, 4), (8, 67, 4), (12, 64, 4),
        # Bar 2 G
        (16, 62, 4), (20, 67, 4), (24, 71, 4), (28, 67, 4),
        # Bar 3 Am
        (32, 69, 4), (36, 72, 4), (40, 76, 4), (44, 72, 4),
        # Bar 4 F
        (48, 65, 4), (52, 69, 4), (56, 72, 4), (60, 69, 4),
        # Bars 5-6: FULL SILENCE (steps 64..95)
        # Bar 7 C
        (96, 60, 4), (100, 64, 4), (104, 67, 4), (108, 64, 4),
        # Bar 8 G carrying 4 steps INTO Bar 9 (steps 124..132)
        (112, 62, 4), (116, 67, 4), (120, 71, 4), (124, 69, 8),
        # Bar 10 Am
        (144, 69, 4), (148, 72, 4), (152, 76, 4), (156, 72, 4),
        # Bar 11 F
        (160, 65, 4), (164, 69, 4), (168, 72, 4), (172, 69, 4),
        # Bar 12 G
        (176, 67, 4), (180, 71, 4), (184, 74, 4), (188, 71, 4),
        # Bars 13-14: FULL SILENCE (steps 192..223)
        # Bar 15 F
        (224, 65, 4), (228, 69, 4), (232, 72, 4), (236, 69, 4),
        # Bar 16 C
        (240, 60, 8), (248, 64, 8),
    ]
    midi_p = syn_dir / "synth_16bar_lead_only.mid"
    mid = MidiFile(type=1, ticks_per_beat=480)
    t0 = MidiTrack([
        MetaMessage("track_name", name="Tempo", time=0),
        MetaMessage("set_tempo", tempo=500000, time=0),
        MetaMessage("time_signature", numerator=4, denominator=4, time=0),
    ])
    t1 = MidiTrack([MetaMessage("track_name", name="lead", time=0)])
    evs = []
    for pos, pt, dur in lead:
        evs.append((pos * 120, Message("note_on", note=pt, velocity=96, channel=0)))
        evs.append(((pos + dur) * 120, Message("note_off", note=pt, velocity=0, channel=0)))
    evs.sort(key=lambda x: x[0])
    prev = 0
    for tick, msg in evs:
        t1.append(msg.copy(time=tick - prev))
        prev = tick
    mid.tracks.extend([t0, t1])
    mid.save(midi_p)

    active, silent = compute_lead_slot_activity_and_silent_bars(lead, 16)
    planner = band_cover.load_planner(PLANNER_CKPT)
    parts = read_parts(midi_p.read_bytes())
    lead_key = band_cover.select_lead_key(parts, 1)
    v4_m, v4_b = load_v4_checkpoint(V4_CKPT)

    results = {}
    for label, v7_p in [
        ("V4_control", None),
        ("V4_plus_V7_rank_plus_change_aux", V7_AUX_CKPT),
        ("V4_plus_V7_rank_only", V7_RANK_CKPT),
    ]:
        if v7_p is None:
            p36 = predict_v4_harmony_36(lead, 16, v4_m, v4_b)
            # Convert 36->24
            p24 = np.array([(c // 3) * 2 + (1 if c % 3 == 1 else 0) for c in p36], dtype=np.int64)
            v7_info = None
        else:
            v7_m, v7_b = load_silent_reranker_checkpoint(v7_p)
            p36, v7_info = predict_v4_with_v7_harmony_36(lead, 16, v4_m, v4_b, v7_m, v7_b)
            p24 = np.array(v7_info["v7_pred24"], dtype=np.int64)

        cov_mid = syn_dir / f"cover_{label}.mid"
        rep = band_cover.write_source_aware_cover(
            cov_mid, planner, mid, parts, lead_key, lead, 16, 120, "metal",
            mode="E", full_song=True, harmony_color_mode="color_layer_v1",
            lead_harmony_checkpoint=V4_CKPT, silent_reranker_checkpoint=v7_p,
        )
        # Measure cover chord preservation directly from generated cover MIDI (full mix incl. lead+color+rhythm+bass)
        cov_parts = read_parts(cov_mid.read_bytes())
        cov_chords = source_harmony(None, cov_parts, None, 32, use_markers=False)
        pres_mm = pres_root = pres_denom = 0
        for sl in range(32):
            c_out = cov_chords[sl]
            if c_out is None:
                continue
            pr, pq = int(p24[sl]) // 2, int(p24[sl]) % 2
            cr = int(c_out.root) % 12
            cq = 0 if 4 in c_out.tones else (1 if 3 in c_out.tones else -1)
            pres_denom += 1
            if cr == pr:
                pres_root += 1
                if cq == pq:
                    pres_mm += 1

        results[label] = {
            "n_slots": 32,
            "silent_full_bar_slots": int(silent.sum()),
            "carryover_bar9_marked_silent": bool(silent[16] or silent[17]),
            "v7_intervened": int(v7_info["n_intervened"]) if v7_info else 0,
            "changed_outside_silent_bars": int(v7_info["changed_outside_silent_bars"]) if v7_info else 0,
            "classification_mm_acc_all": round(float((p24 == gold24).mean()), 4),
            "classification_mm_acc_silent": round(float((p24[silent] == gold24[silent]).mean()), 4),
            "cover_chord_preservation_root": round(pres_root / max(1, pres_denom), 4),
            "cover_chord_preservation_mm": round(pres_mm / max(1, pres_denom), 4),
            "cover_evaluated_slots": pres_denom,
            "notes_by_role": rep["notes_by_role"],
        }
    return results


@torch.inference_mode()
def evaluate_model(
    model: EquivariantLeadHarmonyNet,
    items: list[dict],
    feats_list: list[np.ndarray],
    silent_list: list[np.ndarray],
    device: torch.device,
    rerank_cfg: dict | None,
) -> dict:
    model.eval()
    preds = []
    for f in feats_list:
        x = torch.from_numpy(f).unsqueeze(0).to(device)
        out = model(x)
        logp = F.log_softmax(out["chord24_logits"][0], dim=-1).cpu().numpy()
        if rerank_cfg is not None:
            pchg = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
            p24 = boundary_guided_rerank(logp, pchg, **rerank_cfg)
        else:
            p24 = logp.argmax(axis=-1)
        preds.append(p24)
    return compute_detailed_metrics(items, preds, silent_list)


def collate_batch(batch_items, batch_feats, batch_silent, rng: np.random.Generator,
                  *, slot_mask_p: float, span_mask_p: float, real_silent_w: float, boundary_w: float):
    B = len(batch_items)
    T = max(f.shape[0] for f in batch_feats)
    x = np.zeros((B, T, V8_DIM), dtype=np.float32)
    y24 = np.full((B, T), -100, dtype=np.int64)
    ychg = np.zeros((B, T), dtype=np.float32)
    w_slot = np.zeros((B, T), dtype=np.float32)
    chg_mask = np.zeros((B, T), dtype=np.float32)
    pad_mask = np.ones((B, T), dtype=bool)

    for i, (it, f, sm) in enumerate(zip(batch_items, batch_feats, batch_silent)):
        L = f.shape[0]
        fi = f.copy()
        roots = it["roots"]
        mm = it["majmin"]
        valid = (roots >= 0) & (mm >= 0) & ((mm % 3) < 2)
        g24 = np.where(valid, (mm // 3) * 2 + (mm % 3), -100)
        chg = it["change_lbl"]

        # Random single-slot dropout (V4 recipe) — ONLY when slot_mask_p > 0
        if slot_mask_p > 0.0:
            drop = rng.random(L) < slot_mask_p
            # Zero out current-slot local PC blocks [0:36] & [96:108] while keeping phrase anchors & wider context
            fi[drop, 0:36] = 0.0
            fi[drop, 96:108] = 0.0

        # Tagged contiguous synthetic melody-span masking (strictly separated from real silence via scalar 210!)
        if span_mask_p > 0.0:
            t_cur = 0
            while t_cur < L:
                if (not sm[t_cur]) and (rng.random() < span_mask_p / 3.0):
                    span_l = int(rng.integers(2, 5))
                    s1 = min(L, t_cur + span_l)
                    fi[t_cur:s1, 0:36] = 0.0
                    fi[t_cur:s1, 60:72] = 0.0
                    fi[t_cur:s1, 96:132] = 0.0
                    fi[t_cur:s1, -1] = 1.0  # is_synth_span_masked = 1.0 (NEVER confused with real silence!)
                    t_cur = s1
                else:
                    t_cur += 1

        x[i, :L] = fi
        y24[i, :L] = g24
        ychg[i, :L] = chg
        pad_mask[i, :L] = False

        # Slot weights (real silent / boundary focus)
        w = np.where(valid, 1.0, 0.0).astype(np.float32)
        if real_silent_w != 1.0:
            w = np.where(valid & sm, real_silent_w, w)
        if boundary_w != 1.0:
            is_b = (chg > 0.5) & valid
            w = np.where(is_b, w * boundary_w, w)
        w_slot[i, :L] = w
        for t in range(1, L):
            if valid[t] and valid[t - 1]:
                chg_mask[i, t] = 1.0

    # Random C12 pitch transposition augmentation strictly on training batches
    shifts = rng.integers(0, 12, size=B)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y24)
    for i, sh in enumerate(shifts):
        if sh != 0:
            xt[i] = transpose_mode_features(xt[i], int(sh), N_PC_BLOCKS_V8)
            v = yt[i] >= 0
            r = (yt[i][v] // 2 + int(sh)) % 12
            q = yt[i][v] % 2
            yt[i][v] = r * 2 + q

    return (
        xt,
        yt,
        torch.from_numpy(ychg),
        torch.from_numpy(w_slot),
        torch.from_numpy(chg_mask),
        torch.from_numpy(pad_mask),
    )


def train_phrase_anchor_run(
    run_name: str,
    train_items, train_feats, train_silent,
    val_dev_items, val_dev_feats, val_dev_silent,
    val_all_items, val_all_feats, val_all_silent,
    device: torch.device,
    *,
    seed: int,
    epochs: int,
    lr: float,
    batch_size: int = 16,
    slot_mask_p: float = 0.10,
    span_mask_p: float = 0.0,
    real_silent_w: float = 1.0,
    boundary_w: float = 1.0,
    rerank_cfg: dict | None = None,
    resume_from: Path | None = None,
) -> dict:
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
    if resume_from is not None and resume_from.is_file():
        blob = torch.load(resume_from, map_location=device, weights_only=True)
        model.load_state_dict(blob["state_dict"])

    ema = deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.04)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    best_score = -1.0
    best_epoch = 0
    best_state = None
    best_dev_m = None
    history = []
    n_tr = len(train_items)

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_loss = 0.0
        n_steps = 0
        for st in range(0, n_tr, batch_size):
            idxs = order[st : st + batch_size]
            xt, yt, ychg, w_slot, chg_mask, pad_mask = collate_batch(
                [train_items[j] for j in idxs],
                [train_feats[j] for j in idxs],
                [train_silent[j] for j in idxs],
                rng,
                slot_mask_p=slot_mask_p,
                span_mask_p=span_mask_p,
                real_silent_w=real_silent_w,
                boundary_w=boundary_w,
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
                loss = ce_loss + 0.35 * bce_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # EMA update (0.985 matching V4)
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.985).add_(pm, alpha=0.015)

            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        # Evaluate EMA on VAL_DEV every 2 epochs (and final epoch)
        if ep % 2 == 0 or ep == epochs:
            dev_m = evaluate_model(ema, val_dev_items, val_dev_feats, val_dev_silent, device, rerank_cfg)
            score = dev_m["mm_macro"] + 0.05 * dev_m["exact_chgF1"]
            history.append({"epoch": ep, "loss": round(ep_loss / max(1, n_steps), 4),
                            "dev_mm": dev_m["mm_macro"], "dev_sil_mm": dev_m["silent_mm_micro"],
                            "dev_chgF1": dev_m["exact_chgF1"]})
            if score > best_score:
                best_score = score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                best_dev_m = dev_m

    elapsed = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    # Restore best EMA weights and evaluate on VAL_DEV and full VAL (NEVER test!)
    ema.load_state_dict(best_state)
    val_all_m = evaluate_model(ema, val_all_items, val_all_feats, val_all_silent, device, rerank_cfg)
    ckpt_path = CKPT_DIR / f"{run_name}.pt"
    torch.save({
        "format": "lead_harmony_v8_phrase_anchor",
        "arch": "equivariant",
        "arch_kwargs": arch_kwargs,
        "rerank_cfg": rerank_cfg,
        "state_dict": best_state,
        "meta": {"run_name": run_name, "seed": seed, "best_epoch": best_epoch, "lr": lr},
    }, ckpt_path)

    return {
        "run_name": run_name,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "lr": lr,
        "n_train_songs": n_tr,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "config": {"slot_mask_p": slot_mask_p, "span_mask_p": span_mask_p,
                   "real_silent_w": real_silent_w, "boundary_w": boundary_w,
                   "resumed_from": str(resume_from.name) if resume_from else None},
        "val_dev": best_dev_m,
        "val_all": val_all_m,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "history_tail": history[-5:],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3A] Device: {device}")

    # 1. Synthetic V4 vs V4+V7 verification (classification vs cover preservation separate)
    print("[Stage 3A] 1. Running synthetic V4 vs V4+V7 CLI/cover verification...")
    syn_ver = run_synthetic_v4_v7_verification()
    print(json.dumps(syn_ver, indent=2))

    # 2. Load POP909 train (698) & val (86 -> 43 VAL_DEV / 43 VAL_HOLD); NEVER touch test (86)!
    cache = torch.load(V5_CACHE, map_location="cpu", weights_only=False)
    train_items = cache["train"]
    val_items = cache["val"]
    val_split = json.loads(VAL_SPLIT_JSON.read_text(encoding="utf-8"))
    dev_ids = set(val_split["val_dev_piece_ids"])
    hold_ids = set(val_split["val_hold_piece_ids"])
    val_dev_idx = [i for i, it in enumerate(val_items) if it["piece_id"] in dev_ids]
    val_hold_idx = [i for i, it in enumerate(val_items) if it["piece_id"] in hold_ids]
    assert len(val_dev_idx) == 43 and len(val_hold_idx) == 43

    print("[Stage 3A] 2. Extracting C12-equivariant phrase-boundary anchor features (211d)...")
    t_feat = time.perf_counter()
    tr_f, tr_s = [], []
    for it in train_items:
        f, sm, _ = extract_phrase_anchor_features(it)
        tr_f.append(f)
        tr_s.append(sm)
    va_f, va_s = [], []
    for it in val_items:
        f, sm, _ = extract_phrase_anchor_features(it)
        va_f.append(f)
        va_s.append(sm)
    print(f"  Extracted 698 train + 86 val in {time.perf_counter() - t_feat:.2f}s")

    val_dev_items = [val_items[i] for i in val_dev_idx]
    val_dev_f = [va_f[i] for i in val_dev_idx]
    val_dev_s = [va_s[i] for i in val_dev_idx]
    val_hold_items = [val_items[i] for i in val_hold_idx]
    val_hold_f = [va_f[i] for i in val_hold_idx]
    val_hold_s = [va_s[i] for i in val_hold_idx]

    # 3. Evaluate locked V4 control on exact same VAL_DEV / VAL_HOLD / VAL_ALL
    v4_model, v4_blob = load_v4_checkpoint(V4_CKPT)
    v4_model = v4_model.to(device).eval()
    v4_rcfg = v4_blob.get("rerank_cfg")
    with torch.inference_mode():
        v4_preds_all = []
        for it in val_items:
            xf = slice_feature_mode(it["feats_v4"], v4_blob["feature_mode"])
            out = v4_model(torch.from_numpy(xf).unsqueeze(0).to(device))
            logp = F.log_softmax(out["chord24_logits"][0], dim=-1).cpu().numpy()
            pchg = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
            p24 = boundary_guided_rerank(logp, pchg, **v4_rcfg) if v4_rcfg else logp.argmax(axis=-1)
            v4_preds_all.append(p24)
    v4_ctrl = {
        "val_dev": compute_detailed_metrics(val_dev_items, [v4_preds_all[i] for i in val_dev_idx], val_dev_s),
        "val_hold": compute_detailed_metrics(val_hold_items, [v4_preds_all[i] for i in val_hold_idx], val_hold_s),
        "val_all": compute_detailed_metrics(val_items, v4_preds_all, va_s),
    }
    print(f"[Stage 3A] V4 Control VAL_DEV={v4_ctrl['val_dev']['mm_macro']} (sil={v4_ctrl['val_dev']['silent_mm_micro']}, chgF1={v4_ctrl['val_dev']['exact_chgF1']}) | VAL_ALL={v4_ctrl['val_all']['mm_macro']} (chgF1={v4_ctrl['val_all']['exact_chgF1']})")

    # 4. CUDA smoke test + exact C12 equivariance verification across all 12 semitones!
    print("[Stage 3A] 3. Running CUDA smoke test + C12 equivariance check...")
    smoke_net = EquivariantLeadHarmonyNet(N_PC_BLOCKS_V8, N_SCALARS_V8, d_root=64, num_gru_layers=2, num_attn_layers=1, dropout=0.0).to(device).eval()
    x0 = torch.from_numpy(va_f[0]).unsqueeze(0).to(device)
    with torch.inference_mode():
        o0 = smoke_net(x0)["chord24_logits"][0].cpu().numpy()
        max_eq_err = 0.0
        for sh in range(1, 12):
            xs = transpose_mode_features(x0, sh, N_PC_BLOCKS_V8)
            os_ = smoke_net(xs)["chord24_logits"][0].cpu().numpy()
            # Permute o0 by +sh semitones on roots
            perm = np.array([((r - sh) % 12) * 2 + q for r in range(12) for q in range(2)])
            max_eq_err = max(max_eq_err, float(np.max(np.abs(os_ - o0[:, perm]))))
    print(f"  C12 equivariance max_abs_diff across 11 shifts: {max_eq_err:.2e}")
    assert max_eq_err < 1e-4, f"C12 equivariance broken: {max_eq_err}"

    smoke_res = train_phrase_anchor_run(
        "smoke_3ep",
        train_items[:64], tr_f[:64], tr_s[:64],
        val_dev_items, val_dev_f, val_dev_s,
        val_items, va_f, va_s,
        device, seed=42, epochs=3, lr=1.5e-3, rerank_cfg=v4_rcfg,
    )
    print(f"  Smoke done: {smoke_res['elapsed_s']}s, peak VRAM={smoke_res['peak_vram_mb']} MB, dev_mm={smoke_res['val_dev']['mm_macro']}")

    # 5. Three focused pilots (24 ep, seed=42) separating real-silence focus vs tagged synthetic span masking
    pilots = []
    pilot_specs = [
        ("P1_anchor_v4loss_s42",         dict(slot_mask_p=0.10, span_mask_p=0.00, real_silent_w=1.0, boundary_w=1.0)),
        ("P2_anchor_real_silence_w_s42", dict(slot_mask_p=0.00, span_mask_p=0.00, real_silent_w=1.5, boundary_w=1.25)),
        ("P3_anchor_tagged_span_s42",    dict(slot_mask_p=0.05, span_mask_p=0.12, real_silent_w=1.3, boundary_w=1.15)),
    ]
    for name, cfg in pilot_specs:
        print(f"[Stage 3A] Training pilot {name} (24 ep, lr=1.5e-3)...")
        res = train_phrase_anchor_run(
            name,
            train_items, tr_f, tr_s,
            val_dev_items, val_dev_f, val_dev_s,
            val_items, va_f, va_s,
            device, seed=42, epochs=24, lr=1.5e-3, rerank_cfg=v4_rcfg, **cfg,
        )
        # Also evaluate VAL_HOLD for diagnostic reporting (selection uses VAL_DEV ONLY!)
        m_tmp = EquivariantLeadHarmonyNet(N_PC_BLOCKS_V8, N_SCALARS_V8, d_root=64, num_gru_layers=2, num_attn_layers=1, dropout=0.0).to(device)
        m_tmp.load_state_dict(torch.load(res["checkpoint"], map_location=device, weights_only=True)["state_dict"])
        res["val_hold"] = evaluate_model(m_tmp, val_hold_items, val_hold_f, val_hold_s, device, v4_rcfg)
        pilots.append(res)
        print(f"  {name}: {res['elapsed_s']}s | VRAM={res['peak_vram_mb']}MB | ep={res['best_epoch']} | "
              f"DEV={res['val_dev']['mm_macro']} (sil={res['val_dev']['silent_mm_micro']}, chg={res['val_dev']['exact_chgF1']}) | "
              f"HOLD={res['val_hold']['mm_macro']} (sil={res['val_hold']['silent_mm_micro']}, chg={res['val_hold']['exact_chgF1']}) | "
              f"ALL={res['val_all']['mm_macro']}")

    # 6. Select best pilot strictly on VAL_DEV; extend with decayed LR + 2nd seed (101) ONLY if VAL_DEV improves!
    best_pilot = max(pilots, key=lambda r: r["val_dev"]["mm_macro"] + 0.05 * r["val_dev"]["exact_chgF1"])
    dev_delta = best_pilot["val_dev"]["mm_macro"] - v4_ctrl["val_dev"]["mm_macro"]
    chg_delta = best_pilot["val_dev"]["exact_chgF1"] - v4_ctrl["val_dev"]["exact_chgF1"]
    print(f"[Stage 3A] Best pilot on VAL_DEV: {best_pilot['run_name']} (Δdev_mm={dev_delta:+.4f}, Δdev_chgF1={chg_delta:+.4f})")

    extended_runs = []
    if dev_delta > 0.002 and chg_delta >= -0.005:
        print(f"[Stage 3A] Extending {best_pilot['run_name']} (+24 ep, lr=4e-4) & running 2nd seed (101)...")
        bcfg = {k: best_pilot["config"][k] for k in ("slot_mask_p", "span_mask_p", "real_silent_w", "boundary_w")}
        ext_s42 = train_phrase_anchor_run(
            f"{best_pilot['run_name']}_ext",
            train_items, tr_f, tr_s,
            val_dev_items, val_dev_f, val_dev_s,
            val_items, va_f, va_s,
            device, seed=42, epochs=24, lr=4e-4, rerank_cfg=v4_rcfg,
            resume_from=Path(best_pilot["checkpoint"]), **bcfg,
        )
        m_tmp = EquivariantLeadHarmonyNet(N_PC_BLOCKS_V8, N_SCALARS_V8, d_root=64, num_gru_layers=2, num_attn_layers=1, dropout=0.0).to(device)
        m_tmp.load_state_dict(torch.load(ext_s42["checkpoint"], map_location=device, weights_only=True)["state_dict"])
        ext_s42["val_hold"] = evaluate_model(m_tmp, val_hold_items, val_hold_f, val_hold_s, device, v4_rcfg)
        extended_runs.append(ext_s42)
        print(f"  EXT s42: {ext_s42['elapsed_s']}s | DEV={ext_s42['val_dev']['mm_macro']} (chg={ext_s42['val_dev']['exact_chgF1']}) | "
              f"HOLD={ext_s42['val_hold']['mm_macro']} (sil={ext_s42['val_hold']['silent_mm_micro']}, chg={ext_s42['val_hold']['exact_chgF1']}) | ALL={ext_s42['val_all']['mm_macro']}")

        # 2nd seed (101): full 24 ep @ 1.5e-3 + 24 ep @ 4e-4
        s101_a = train_phrase_anchor_run(
            f"{best_pilot['run_name'].replace('_s42', '_s101')}",
            train_items, tr_f, tr_s,
            val_dev_items, val_dev_f, val_dev_s,
            val_items, va_f, va_s,
            device, seed=101, epochs=24, lr=1.5e-3, rerank_cfg=v4_rcfg, **bcfg,
        )
        ext_s101 = train_phrase_anchor_run(
            f"{best_pilot['run_name'].replace('_s42', '_s101')}_ext",
            train_items, tr_f, tr_s,
            val_dev_items, val_dev_f, val_dev_s,
            val_items, va_f, va_s,
            device, seed=101, epochs=24, lr=4e-4, rerank_cfg=v4_rcfg,
            resume_from=Path(s101_a["checkpoint"]), **bcfg,
        )
        m_tmp.load_state_dict(torch.load(ext_s101["checkpoint"], map_location=device, weights_only=True)["state_dict"])
        ext_s101["val_hold"] = evaluate_model(m_tmp, val_hold_items, val_hold_f, val_hold_s, device, v4_rcfg)
        extended_runs.append(ext_s101)
        print(f"  EXT s101: {ext_s101['elapsed_s']}s | DEV={ext_s101['val_dev']['mm_macro']} (chg={ext_s101['val_dev']['exact_chgF1']}) | "
              f"HOLD={ext_s101['val_hold']['mm_macro']} (sil={ext_s101['val_hold']['silent_mm_micro']}, chg={ext_s101['val_hold']['exact_chgF1']}) | ALL={ext_s101['val_all']['mm_macro']}")
    else:
        print("[Stage 3A] Early cut: no pilot cleared VAL_DEV threshold -> keeping V4 + optional V7 and transferring budget to Stage 3B!")

    report = {
        "synthetic_v4_v7_verification": syn_ver,
        "v7_selection_note": (
            "Selection between V7 rank_plus_change_aux (tau=0.05) and rank_only (tau=0.10) is based STRICTLY "
            "on POP909 development protocol (VAL_DEV NLL 0.9329 vs 0.9334; VAL_DEV silent +37.7 vs +34.0; "
            "VAL_HOLD silent +36.0 vs +34.0, both 3/3 seeds improving chgF1), NEVER on historical RWC-Pop."
        ),
        "c12_equivariance_max_abs_diff": max_eq_err,
        "v4_control": v4_ctrl,
        "smoke": smoke_res,
        "pilots": pilots,
        "extended_multiseed": extended_runs,
        "old_test_and_rwc_pop_touched": False,
    }
    (OUT / "stage3a_harmony_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3A] Saved full report to {OUT / 'stage3a_harmony_report.json'}")


if __name__ == "__main__":
    main()
