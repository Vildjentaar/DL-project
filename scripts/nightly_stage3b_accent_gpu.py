"""Stage 3B (arrangement_nightly_v1): RoleVelocityNet zero-leak audit, velocity-cap rule baseline,
and RTX 5070 multi-seed (42, 101) zero-reference-velocity-leakage training for drums/rhythm/bass.

Strict guarantees:
- ZERO reference velocity leakage into model inputs (target-role velocities are NEVER input features).
- Note onset steps, pitches, durations, and riff core remain 100% FIXED.
- Trained strictly on clean group-disjoint local starock multi-track data (accent_role_manifest.csv,
  ZERO POP909 piano velocity!).
- Compares separately per role (drums, rhythm, bass):
    0) Mode E (legacy velocities)
    1) role_velocity_v2 (fair zero-source-velocity evaluation)
    2) role_velocity_v2 (zero-source-velocity) + simple busy-lead velocity-cap rule
    3) RoleVelocityNetV3 (RTX 5070 zero-leak trained, seeds 42 & 101)
    4) RoleVelocityNetV3 + busy-lead velocity-cap rule
- Reports constant-velocity songs separately with rhythmic beat metrics (NOT velocity F1).
- Evaluates motif_dev 6 full songs for busy-lead rhythm velocity vs lead velocity, strong-beat
  contrast, and exact guitar-bass / bass-kick preservation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mido import MidiFile

from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import (
    SUPPORTED_ROLES,
    VEL_FEATURES,
    VEL_FEATURES_V3,
    RoleVelocityNet,
    apply_busy_lead_velocity_cap,
    apply_role_velocity_models,
    build_role_attack_features,
    build_role_attack_features_v3,
    extract_lead_bar_velocities,
    extract_source_role_velocity_map,
    load_velocity_models,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
CLEAN_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
V2_VEL_CKPT = ROOT / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"
MANIFEST_CSV = ROOT / "outputs/arrangement_quality_v2/accent_role_manifest.csv"
MOTIF_DEV_DIR = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff\outputs\arrangement_dev")

OUT = ROOT / "outputs/arrangement_nightly_v1/stage3b_accent"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_sequences_v3(manifest_rows: list[dict], planner, *, max_train: int = 340, max_eval: int = 90, bars_cap: int = 16) -> dict:
    """Extract fixed Mode E attack grids + zero-leak 22d features (and 18d zeroed-vel v2 features) per role."""
    seqs = {sp: {r: [] for r in SUPPORTED_ROLES} for sp in ("train", "val", "test")}
    const_vel_eval = []
    counts = Counter()

    for row in manifest_rows:
        sp = row["accent_split"]
        limit = max_train if sp == "train" else max_eval
        if counts[sp] >= limit:
            continue
        fp = Path(row["midi_path"])
        if not fp.is_file():
            continue
        try:
            raw = fp.read_bytes()
            parts = read_parts(raw)
            if not parts:
                continue
            src_mid = MidiFile(file=BytesIO(raw))
            lead_key = band_cover.select_lead_key(parts, None)
            all_lead = monophonic(parts[lead_key])
            total_bars = min(bars_cap, max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16))
            win_lead = [(p, pt, min(d, total_bars * 16 - p)) for p, pt, d in all_lead if p < total_bars * 16]
            if len(win_lead) < 8:
                continue

            harmony, groove = band_cover.plan(planner, win_lead, total_bars, "metal")
            role_events = band_cover.arrange(win_lead, harmony, groove, "metal", thresholds=planner.groove_thresholds)
            a_notes = sa.to_notes(role_events)
            win_parts = sa.slice_parts(parts, 0, total_bars)
            chords = source_harmony(None, win_parts, lead_key, total_bars * 2, use_markers=False)
            bar_cnts = sa.bar_activity(win_parts, lead_key, total_bars)
            levels, flat = sa.activity_levels(bar_cnts, full_song=False)
            lead_bars = sa.lead_activity(win_lead, total_bars)
            lead_bar_vels = extract_lead_bar_velocities(src_mid, lead_key, 1, total_bars)

            e_notes, e_rep = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, win_lead, "metal", total_bars,
                full_song=False, counts=bar_cnts,
            )
            tiers = e_rep["tiers"]
            src_map = extract_source_role_velocity_map(src_mid, win_parts, lead_key, 1, total_bars)
        except Exception:
            continue

        counts[sp] += 1
        lead_onsets_bar = np.zeros(total_bars, dtype=int)
        for p, _, d in win_lead:
            if d > 0 and (p // 16) < total_bars:
                lead_onsets_bar[p // 16] += 1

        for role in SUPPORTED_ROLES:
            r_notes = [n for n in e_notes if n.role == role]
            if len(r_notes) < 8:
                continue
            by_step = defaultdict(list)
            for n in r_notes:
                by_step[n.step].append(n)
            steps = sorted(by_step)
            kinds = [by_step[st][0].kind for st in steps]
            orig_vels = np.array([max(n.vel for n in by_step[st]) for st in steps], dtype=np.float32)

            src_info = src_map[role]
            if not src_info["has_var_vel"]:
                if sp in ("val", "test"):
                    src_steps = set(src_info["by_step"].keys())
                    r_rhy = {s for s in src_steps if s % 4 == 0}
                    g_rhy = {s for s in steps if s % 4 == 0}
                    if r_rhy or g_rhy:
                        const_vel_eval.append({
                            "split": sp, "role": role,
                            "strong_beat_f1": round(2 * len(r_rhy & g_rhy) / (len(r_rhy) + len(g_rhy)), 4),
                        })
                continue

            src_by_step = src_info["by_step"]
            src_onsets = set(src_by_step.keys())
            # Strictly ZERO reference velocity in x_v3 AND zeroed in x_v2_noleak!
            x_v3 = build_role_attack_features_v3(
                steps, kinds, src_onsets, levels, tiers, win_lead, lead_bar_vels, total_bars
            )
            x_v2_noleak = build_role_attack_features(steps, kinds, src_info, levels, tiers)
            x_v2_noleak[:, 8:11] = 0.0  # remove reference velocity leakage

            y_acc = np.array([1.0 if (st in src_by_step and src_by_step[st][1] > 0.5) else 0.0 for st in steps], dtype=np.float32)
            y_dv = np.array([float(np.clip(src_by_step[st][0] * 8.0, -16.0, 16.0)) if st in src_by_step else -4.0 for st in steps], dtype=np.float32)
            ref_acc_steps = {st for st, (_, acc) in src_by_step.items() if acc > 0.5}
            ref_all_steps = set(src_by_step.keys())

            seqs[sp][role].append({
                "cid": row["composition_id"],
                "bars": total_bars,
                "x_v3": x_v3,
                "x_v2_noleak": x_v2_noleak,
                "y_acc": y_acc,
                "y_dv": y_dv,
                "steps": steps,
                "kinds": kinds,
                "orig_vels": orig_vels,
                "ref_acc_steps": ref_acc_steps,
                "ref_all_steps": ref_all_steps,
                "lead_bars": lead_bars,
                "lead_onsets_bar": lead_onsets_bar,
                "lead_bar_vels": lead_bar_vels,
            })

    return {"seqs": seqs, "songs_processed": dict(counts), "const_vel_eval": const_vel_eval}


def apply_cap_to_step_vels(item: dict, vels: np.ndarray, *, busy_thr: int = 4, margin: float = 5.0) -> np.ndarray:
    """Apply busy-lead rhythm velocity ceiling rule preserving within-bar relative strong-beat contrast."""
    out = vels.copy()
    steps = item["steps"]
    lb_cnt = item["lead_onsets_bar"]
    lb_vel = item["lead_bar_vels"]
    for b in range(item["bars"]):
        if lb_cnt[b] < busy_thr:
            continue
        cap = float(np.clip(round(float(lb_vel[b]) - margin), 66, 92))
        idxs = [i for i, st in enumerate(steps) if (st // 16) == b]
        if not idxs:
            continue
        bmax = float(np.max(out[idxs]))
        if bmax > cap:
            shift = bmax - cap
            for i in idxs:
                out[i] = float(np.clip(out[i] - shift, 44.0, cap))
    return out


def predict_step_vels(net: RoleVelocityNet, items: list[dict], role: str, *, feat_key: str, thr: float, device: torch.device, cap_rhythm: bool = False) -> list[np.ndarray]:
    net.eval()
    lo_v, hi_v = (46, 118) if role == "drums" else ((48, 112) if role == "bass" else (46, 112))
    out_list = []
    with torch.inference_mode():
        for it in items:
            x = torch.from_numpy(it[feat_key]).unsqueeze(0).to(device)
            logits, deltas = net(x)
            probs = torch.sigmoid(logits[0]).cpu().numpy()
            dvels = deltas[0].cpu().numpy()
            orig = it["orig_vels"]
            med = float(np.median(orig))
            vels = np.zeros_like(orig)
            for i, (ov, pr, dv) in enumerate(zip(orig, probs, dvels)):
                if pr >= thr:
                    tv = max(med + 4.0, float(ov) + 0.5 * float(dv) + 6.0 * (float(pr) - thr))
                else:
                    tv = min(med - 2.0, float(ov) + 0.5 * float(dv) - 6.0 * (thr - float(pr)))
                vels[i] = float(np.clip(round(tv), lo_v, hi_v))
            if cap_rhythm and role == "rhythm":
                vels = apply_cap_to_step_vels(it, vels)
            out_list.append(vels)
    return out_list


def eval_role_predictions(items: list[dict], role: str, pred_vels_list: list[np.ndarray]) -> dict:
    tp = fp = fn = 0
    w_miss = w_fp = missed_att = unnec_att = 0
    song_f1s = []
    strong_margins = []
    busy_rhy_exceeds_lead = 0
    busy_rhy_bars = 0
    busy_rhy_vels = []

    for it, vels in zip(items, pred_vels_list):
        steps = it["steps"]
        gen_all = set(steps)
        med = float(np.median(vels))
        gen_acc = {st for st, v in zip(steps, vels) if v > med}
        ref_acc = it["ref_acc_steps"]
        ref_all = it["ref_all_steps"]

        s_tp = len(ref_acc & gen_acc)
        s_fp = len(gen_acc - ref_acc)
        s_fn = len(ref_acc - gen_acc)
        tp += s_tp
        fp += s_fp
        fn += s_fn
        if (2 * s_tp + s_fp + s_fn) > 0:
            song_f1s.append(2 * s_tp / (2 * s_tp + s_fp + s_fn))

        for st in ref_acc - gen_acc:
            if st in gen_all:
                w_miss += 1
            else:
                missed_att += 1
        for st in gen_acc - ref_acc:
            if st in ref_all:
                w_fp += 1
            else:
                unnec_att += 1

        # Strong-beat hierarchy check: mean vel on pos in (0, 8) vs offbeats (pos % 4 != 0)
        sb = [float(v) for st, v in zip(steps, vels) if (st % 16) in (0, 8)]
        ob = [float(v) for st, v in zip(steps, vels) if (st % 4) != 0]
        if sb and ob:
            strong_margins.append(float(np.mean(sb) - np.mean(ob)))

        if role == "rhythm":
            lb_cnt = it["lead_onsets_bar"]
            lb_vel = it["lead_bar_vels"]
            for b in range(it["bars"]):
                if lb_cnt[b] >= 4:
                    bv = [float(v) for st, v in zip(steps, vels) if (st // 16) == b]
                    if bv:
                        busy_rhy_bars += 1
                        mv = float(np.mean(bv))
                        busy_rhy_vels.append(mv)
                        if mv > float(lb_vel[b]):
                            busy_rhy_exceeds_lead += 1

    micro_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    return {
        "n_songs": len(items),
        "macro_accent_f1": round(float(np.mean(song_f1s)), 4) if song_f1s else 0.0,
        "micro_accent_f1": round(micro_f1, 4),
        "right_step_wrong_vel_total": int(w_miss + w_fp),
        "right_step_wrong_vel_miss": int(w_miss),
        "right_step_wrong_vel_fp": int(w_fp),
        "missed_accent_attack": int(missed_att),
        "unnecessary_accent_attack": int(unnec_att),
        "strong_minus_offbeat_vel": round(float(np.mean(strong_margins)), 2) if strong_margins else 0.0,
        "busy_lead_rhy_mean_vel": round(float(np.mean(busy_rhy_vels)), 2) if busy_rhy_vels else None,
        "busy_lead_rhy_exceeds_lead_rate": round(busy_rhy_exceeds_lead / max(1, busy_rhy_bars), 4) if busy_rhy_bars else None,
    }


def train_role_v3(
    role: str,
    train_items: list[dict],
    val_items: list[dict],
    device: torch.device,
    *,
    seed: int,
    epochs: int = 32,
    lr: float = 1.5e-3,
    hidden: int = 64,
) -> tuple[RoleVelocityNet, float, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    net = RoleVelocityNet(in_dim=VEL_FEATURES_V3, hidden=hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    # Class balance pos_weight from train split only
    all_y = np.concatenate([it["y_acc"] for it in train_items])
    pos_rate = float(np.clip(all_y.mean(), 0.05, 0.95))
    pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    best_val_f1 = -1.0
    best_ep = 0
    best_thr = 0.50
    best_state = None

    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train_items))
        for st in range(0, len(train_items), 16):
            batch = [train_items[j] for j in order[st : st + 16]]
            B = len(batch)
            L = max(it["x_v3"].shape[0] for it in batch)
            x = np.zeros((B, L, VEL_FEATURES_V3), dtype=np.float32)
            ya = np.zeros((B, L), dtype=np.float32)
            yd = np.zeros((B, L), dtype=np.float32)
            mask = np.zeros((B, L), dtype=np.float32)
            busy_lead_mask = np.zeros((B, L), dtype=np.float32)
            for i, it in enumerate(batch):
                n = it["x_v3"].shape[0]
                x[i, :n] = it["x_v3"]
                ya[i, :n] = it["y_acc"]
                yd[i, :n] = it["y_dv"]
                mask[i, :n] = 1.0
                if role == "rhythm":
                    # Gently encourage restrained rhythm delta_vel when lead is dense (>=4 onsets -> feat 19 >= 0.4)
                    busy_lead_mask[i, :n] = (it["x_v3"][:, 19] >= 0.4).astype(np.float32)

            xt = torch.from_numpy(x).to(device)
            yat = torch.from_numpy(ya).to(device)
            ydt = torch.from_numpy(yd).to(device)
            mt = torch.from_numpy(mask).to(device)
            blt = torch.from_numpy(busy_lead_mask).to(device)

            opt.zero_grad(set_to_none=True)
            logits, dv = net(xt)
            bce = F.binary_cross_entropy_with_logits(logits, yat, pos_weight=pos_w, reduction="none")
            l_acc = (bce * mt).sum() / mt.sum().clamp_min(1.0)
            l_dv = (F.smooth_l1_loss(dv, ydt, reduction="none") * mt).sum() / mt.sum().clamp_min(1.0)
            # Small busy-lead over-boost penalty for rhythm guitar only (penalize positive dv > +4 under busy lead)
            l_lead = ((F.relu(dv - 4.0) ** 2) * blt).sum() / blt.sum().clamp_min(1.0) if role == "rhythm" else 0.0
            loss = l_acc + 0.05 * l_dv + 0.02 * l_lead
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep % 4 == 0 or ep == epochs:
            for cand_thr in (0.42, 0.48, 0.54, 0.60):
                pv = predict_step_vels(net, val_items, role, feat_key="x_v3", thr=cand_thr, device=device)
                em = eval_role_predictions(val_items, role, pv)
                if em["macro_accent_f1"] > best_val_f1:
                    best_val_f1 = em["macro_accent_f1"]
                    best_ep = ep
                    best_thr = cand_thr
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    net.load_state_dict(best_state)
    net.eval()
    return net, best_thr, {
        "role": role, "seed": seed, "epochs": epochs, "best_epoch": best_ep,
        "lr": lr, "n_train": len(train_items), "n_val": len(val_items),
        "best_val_macro_f1": round(best_val_f1, 4), "best_thr": best_thr,
        "elapsed_s": round(elapsed, 2), "peak_vram_mb": round(peak_vram, 1),
    }


def eval_motif_dev_full_songs(planner, v2_models, v2_meta, v3_models, v3_meta) -> list[dict]:
    """Audit busy-lead rhythm guitar velocity, strong-beat hierarchy, and exact band lock on motif_dev 6 full songs."""
    from run_section_energy_eval_v1 import MOTIF_DEV_6
    rows = []
    for entry in MOTIF_DEV_6:
        mp = Path(entry["path"])
        if not mp.is_file():
            continue
        raw = mp.read_bytes()
        parts = read_parts(raw)
        src_mid = MidiFile(file=BytesIO(raw))
        lead_key = band_cover.select_lead_key(parts, None)
        all_lead = monophonic(parts[lead_key])
        bars = max(8, (max(p + d for ns in parts.values() for p, _, d in ns) + 15) // 16)
        win_lead = [(p, pt, min(d, bars * 16 - p)) for p, pt, d in all_lead if p < bars * 16]
        harmony, groove = band_cover.plan(planner, win_lead, bars, "metal")
        role_events = band_cover.arrange(win_lead, harmony, groove, "metal", thresholds=planner.groove_thresholds)
        a_notes = sa.to_notes(role_events)
        win_parts = sa.slice_parts(parts, 0, bars)
        chords = source_harmony(src_mid, win_parts, lead_key, bars * 2, use_markers=True)
        bar_cnts = sa.bar_activity(win_parts, lead_key, bars)
        levels, flat = sa.activity_levels(bar_cnts, full_song=True)
        lead_bars = sa.lead_activity(win_lead, bars)
        lead_bar_vels = extract_lead_bar_velocities(src_mid, lead_key, 1, bars)
        lead_onsets_bar = np.zeros(bars, dtype=int)
        for p, _, d in win_lead:
            if d > 0 and (p // 16) < bars:
                lead_onsets_bar[p // 16] += 1

        base_notes, e_rep = cb.build_cohesive_mode_e(
            a_notes, chords, levels, flat, lead_bars, win_lead, "metal", bars,
            full_song=True, counts=bar_cnts, section_energy_mode="role_guided_v1",
            harmony_color_mode="color_layer_v1", window_parts=win_parts, lead_key=lead_key,
        )
        tiers = e_rep["tiers"]

        def _measure(notes_list):
            # Busy-lead rhythm vel vs lead vel + strong-beat margin + onset invariance
            busy_v = []
            busy_lv = []
            sb, ob = [], []
            for n in notes_list:
                if n.role == "rhythm":
                    b = n.step // 16
                    if b < bars and lead_onsets_bar[b] >= 4:
                        busy_v.append(float(n.vel))
                        busy_lv.append(float(lead_bar_vels[b]))
                    if (n.step % 16) in (0, 8):
                        sb.append(float(n.vel))
                    elif (n.step % 4) != 0:
                        ob.append(float(n.vel))
            onsets_same = [(n.role, n.step, n.pitch, n.dur) for n in notes_list] == [
                (n.role, n.step, n.pitch, n.dur) for n in base_notes
            ]
            return {
                "busy_rhy_vel": round(float(np.mean(busy_v)), 2) if busy_v else None,
                "lead_vel": round(float(np.mean(busy_lv)), 2) if busy_lv else None,
                "rhy_minus_lead": round(float(np.mean(busy_v) - np.mean(busy_lv)), 2) if busy_v else None,
                "strong_minus_offbeat": round(float(np.mean(sb) - np.mean(ob)), 2) if (sb and ob) else 0.0,
                "exact_onset_pitch_dur_preserved": onsets_same,
            }

        v2_prod, _ = apply_role_velocity_models(
            base_notes, v2_models, src_mid, win_parts, lead_key, levels, tiers, 1, bars,
            accent_thresholds=v2_meta.get("thresholds"), lead_notes=win_lead,
        )
        v2_noleak, _ = apply_role_velocity_models(
            base_notes, v2_models, src_mid, win_parts, lead_key, levels, tiers, 1, bars,
            accent_thresholds=v2_meta.get("thresholds"), lead_notes=win_lead, zero_source_velocity=True,
        )
        v2_cap, _ = apply_busy_lead_velocity_cap(v2_noleak, win_lead, lead_bar_vels, bars)
        v3_notes, _ = apply_role_velocity_models(
            base_notes, v3_models, src_mid, win_parts, lead_key, levels, tiers, 1, bars,
            accent_thresholds=v3_meta.get("thresholds"), lead_notes=win_lead,
        )
        v3_cap, _ = apply_busy_lead_velocity_cap(v3_notes, win_lead, lead_bar_vels, bars)

        rows.append({
            "song": entry.get("label") or entry.get("title") or mp.stem,
            "bars": bars,
            "ModeE": _measure(base_notes),
            "v2_prod_leaky": _measure(v2_prod),
            "v2_noleak": _measure(v2_noleak),
            "v2_noleak_plus_cap": _measure(v2_cap),
            "v3_noleak": _measure(v3_notes),
            "v3_noleak_plus_cap": _measure(v3_cap),
        })
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3B] Device: {device}")
    planner = band_cover.load_planner(CLEAN_CKPT)
    with MANIFEST_CSV.open(encoding="utf-8-sig") as f:
        manifest_rows = list(csv.DictReader(f))

    print(f"[Stage 3B] Extracting zero-leak sequences from {len(manifest_rows)} starock manifest entries (ZERO POP909 piano)...")
    t0 = time.perf_counter()
    data = extract_sequences_v3(manifest_rows, planner)
    print(f"  Extracted in {time.perf_counter() - t0:.2f}s | songs={data['songs_processed']}")
    for sp in ("train", "val", "test"):
        print(f"  {sp}: " + ", ".join(f"{r}={len(data['seqs'][sp][r])}" for r in SUPPORTED_ROLES))

    v2_models, v2_meta = load_velocity_models(V2_VEL_CKPT)
    v2_thrs = v2_meta.get("thresholds", {r: 0.50 for r in SUPPORTED_ROLES})
    for r in v2_models:
        v2_models[r] = v2_models[r].to(device).eval()

    # 1. Baseline & No-Leak Audit on VAL and TEST
    audit = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        for role in SUPPORTED_ROLES:
            items = data["seqs"][sp][role]
            mode_e_v = [it["orig_vels"] for it in items]
            mode_e_cap = [apply_cap_to_step_vels(it, it["orig_vels"]) if role == "rhythm" else it["orig_vels"] for it in items]
            v2_nl_v = predict_step_vels(v2_models[role], items, role, feat_key="x_v2_noleak", thr=float(v2_thrs.get(role, 0.5)), device=device)
            v2_nl_cap = predict_step_vels(v2_models[role], items, role, feat_key="x_v2_noleak", thr=float(v2_thrs.get(role, 0.5)), device=device, cap_rhythm=True)
            audit[sp][role] = {
                "ModeE": eval_role_predictions(items, role, mode_e_v),
                "ModeE_plus_cap": eval_role_predictions(items, role, mode_e_cap),
                "v2_noleak": eval_role_predictions(items, role, v2_nl_v),
                "v2_noleak_plus_cap": eval_role_predictions(items, role, v2_nl_cap),
            }

    # 2. Smoke test (3 ep, 48 train songs on drums)
    smoke_net, _, smoke_info = train_role_v3(
        "drums", data["seqs"]["train"]["drums"][:48], data["seqs"]["val"]["drums"], device, seed=42, epochs=3
    )
    print(f"[Stage 3B] Smoke done: {smoke_info['elapsed_s']}s, VRAM={smoke_info['peak_vram_mb']}MB")

    # 3. Train RoleVelocityNetV3 across 2 seeds (42, 101) per role on RTX 5070
    v3_results = {}
    saved_ckpts = {}
    seed_models = {}
    for seed in (42, 101):
        s_models = {}
        s_thrs = {}
        s_train_meta = {}
        s_eval = {"val": {}, "test": {}}
        for role in SUPPORTED_ROLES:
            net, thr, tinfo = train_role_v3(
                role, data["seqs"]["train"][role], data["seqs"]["val"][role], device, seed=seed, epochs=32, lr=1.5e-3, hidden=64
            )
            s_models[role] = net
            s_thrs[role] = thr
            s_train_meta[role] = tinfo
            for sp in ("val", "test"):
                items = data["seqs"][sp][role]
                pv = predict_step_vels(net, items, role, feat_key="x_v3", thr=thr, device=device, cap_rhythm=False)
                pv_cap = predict_step_vels(net, items, role, feat_key="x_v3", thr=thr, device=device, cap_rhythm=True)
                s_eval[sp][role] = {
                    "v3_noleak": eval_role_predictions(items, role, pv),
                    "v3_noleak_plus_cap": eval_role_predictions(items, role, pv_cap),
                }
            print(f"  [seed={seed} {role}] {tinfo['elapsed_s']}s VRAM={tinfo['peak_vram_mb']}MB | "
                  f"VAL F1: ModeE={audit['val'][role]['ModeE']['macro_accent_f1']} -> v2_nl={audit['val'][role]['v2_noleak']['macro_accent_f1']} -> v3={s_eval['val'][role]['v3_noleak']['macro_accent_f1']} | "
                  f"TEST F1: ModeE={audit['test'][role]['ModeE']['macro_accent_f1']} -> v2_nl={audit['test'][role]['v2_noleak']['macro_accent_f1']} -> v3={s_eval['test'][role]['v3_noleak']['macro_accent_f1']}")

        ckpt_p = OUT / f"role_velocity_v3_noleak_s{seed}.pt"
        torch.save({
            "in_dim": VEL_FEATURES_V3,
            "hidden": 64,
            "feature_version": "v3_zero_leak",
            "models": {r: {k: v.cpu() for k, v in s_models[r].state_dict().items()} for r in SUPPORTED_ROLES},
            "meta": {"seed": seed, "thresholds": s_thrs, "pop909_piano_used": False, "reference_velocity_leakage": False},
        }, ckpt_p)
        saved_ckpts[f"s{seed}"] = {"path": str(ckpt_p), "sha256": sha256_file(ckpt_p), "thresholds": s_thrs}
        v3_results[f"s{seed}"] = {"train": s_train_meta, "eval": s_eval}
        seed_models[seed] = (s_models, {"thresholds": s_thrs})

    # 4. Constant-velocity rhythmic beat metrics (separate from velocity F1!)
    const_summary = {}
    for role in SUPPORTED_ROLES:
        vals = [x["strong_beat_f1"] for x in data["const_vel_eval"] if x["role"] == role]
        const_summary[role] = {"n_songs": len(vals), "mean_strong_beat_f1": round(float(np.mean(vals)), 4) if vals else None}

    # 5. Audit on motif_dev 6 full songs (using s42 CPU models)
    v2_cpu = {r: m.cpu().eval() for r, m in v2_models.items()}
    v3_cpu = {r: m.cpu().eval() for r, m in seed_models[42][0].items()}
    motif_rows = eval_motif_dev_full_songs(planner, v2_cpu, v2_meta, v3_cpu, seed_models[42][1])

    report = {
        "pop909_piano_used": False,
        "reference_velocity_leakage": False,
        "songs_processed": data["songs_processed"],
        "smoke": smoke_info,
        "baseline_and_noleak_audit": audit,
        "v3_multiseed": v3_results,
        "checkpoints": saved_ckpts,
        "constant_velocity_rhythmic_metrics": const_summary,
        "motif_dev_full_song_audit": motif_rows,
    }
    (OUT / "stage3b_accent_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3B] Saved full report to {OUT / 'stage3b_accent_report.json'}")


if __name__ == "__main__":
    main()
