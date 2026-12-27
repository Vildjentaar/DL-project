"""Stage 2 (arrangement_nightly_v2): Fair Zero-Leak Role-Based Accent Training on RTX 5070.

1. Strict 4-way fixed comparison on the SAME songs & attacks (thresholds tuned ONLY on val):
   - v2_noleak, v2_noleak + busy_lead_cap, v3_noleak, v3_noleak + busy_lead_cap.
2. Separate drums / rhythm / bass evaluation + wrong-velocity vs missed-attack decomposition.
3. Zero-reference-velocity-leakage cross-role structural features (`VEL_FEATURES_V4 = 32`: IOI prev/next,
   duration, pitch jump, relative pitch, chord-root change, kick/snare/rhythm-open co-onsets, section entry).
4. RTX 5070 protocol: smoke (3 ep) -> short ablation (24 ep: v4_bce vs v4_rank_margin) per role ->
   extended training with LR decay (32 + 24 ep, 1.5e-3 -> 3e-4) ONLY on roles improving val F1 ->
   3-seed repeatability (42, 101, 202) -> modular per-role best checkpoint (NEVER forces a regressing role!).
5. Constant-velocity sources reported separately with rhythmic strong-beat F1; motif_dev 6-song audit.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from copy import deepcopy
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
    VEL_FEATURES_V4,
    RoleVelocityNet,
    apply_busy_lead_velocity_cap,
    apply_role_velocity_models,
    build_role_attack_features,
    build_role_attack_features_v3,
    build_role_attack_features_v4,
    extract_lead_bar_velocities,
    extract_source_role_velocity_map,
    load_velocity_models,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
CLEAN_CKPT = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
V2_CKPT = ROOT / "outputs/arrangement_quality_v2/accent_pilot/role_velocity_v2.pt"
V3_CKPT = ROOT / "outputs/arrangement_nightly_v1/stage3b_accent/role_velocity_v3_noleak_s42.pt"
MANIFEST_CSV = ROOT / "outputs/arrangement_quality_v2/accent_role_manifest.csv"

OUT = ROOT / "outputs/arrangement_nightly_v2/stage2_accent"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract_all_role_sequences(manifest_rows: list[dict], planner, *, max_train: int = 420, max_eval: int = 100, bars_cap: int = 16) -> dict:
    """Extract fixed Mode E attack grids + zero-leak v2/v3/v4 feature matrices per role (ZERO POP909 piano!)."""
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

        # Cross-role runtime onset sets (100% zero reference velocity leakage!)
        kick_steps = {n.step for n in e_notes if n.role == "drums" and n.pitch in (sa.KICK, 35, 36)}
        snare_steps = {n.step for n in e_notes if n.role == "drums" and n.pitch in (sa.SNARE, 38, 40)}
        rhy_open_steps = {n.step for n in e_notes if n.role == "rhythm" and n.kind in ("open", "sustain")}
        bass_slot_p: dict[int, int] = {}
        for n in e_notes:
            if n.role == "bass":
                bass_slot_p.setdefault(n.step // 8, n.pitch % 12)
        chord_chg_slots: set[int] = set()
        prev_bp = None
        for sl in sorted(bass_slot_p):
            if prev_bp is not None and bass_slot_p[sl] != prev_bp:
                chord_chg_slots.add(sl)
            prev_bp = bass_slot_p[sl]

        for role in SUPPORTED_ROLES:
            r_notes = [n for n in e_notes if n.role == role]
            if len(r_notes) < 8:
                continue
            by_step = defaultdict(list)
            for n in r_notes:
                by_step[n.step].append(n)
            steps = sorted(by_step)
            kinds = [by_step[st][0].kind for st in steps]
            pitches = [min(n.pitch for n in by_step[st]) for st in steps]
            durs = [max(n.dur for n in by_step[st]) for st in steps]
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
            x_v2_nl = build_role_attack_features(steps, kinds, src_info, levels, tiers)
            x_v2_nl[:, 8:11] = 0.0  # strictly zero reference velocity!
            x_v3 = build_role_attack_features_v3(
                steps, kinds, src_onsets, levels, tiers, win_lead, lead_bar_vels, total_bars
            )
            x_v4 = build_role_attack_features_v4(
                steps, kinds, pitches, durs, src_onsets, levels, tiers, win_lead, lead_bar_vels, total_bars,
                kick_steps=kick_steps, snare_steps=snare_steps,
                rhythm_open_steps=rhy_open_steps, chord_change_slots=chord_chg_slots,
            )

            y_acc = np.array([1.0 if (st in src_by_step and src_by_step[st][1] > 0.5) else 0.0 for st in steps], dtype=np.float32)
            y_dv = np.array([float(np.clip(src_by_step[st][0] * 8.0, -16.0, 16.0)) if st in src_by_step else -4.0 for st in steps], dtype=np.float32)
            seqs[sp][role].append({
                "cid": row["composition_id"],
                "bars": total_bars,
                "x_v2_nl": x_v2_nl,
                "x_v3": x_v3,
                "x_v4": x_v4,
                "y_acc": y_acc,
                "y_dv": y_dv,
                "steps": steps,
                "orig_vels": orig_vels,
                "ref_acc_steps": {st for st, (_, acc) in src_by_step.items() if acc > 0.5},
                "ref_all_steps": set(src_by_step.keys()),
                "lead_onsets_bar": lead_onsets_bar,
                "lead_bar_vels": lead_bar_vels,
            })

    return {"seqs": seqs, "songs_processed": dict(counts), "const_vel_eval": const_vel_eval}


def apply_cap_to_step_vels(item: dict, vels: np.ndarray, *, busy_thr: int = 4, margin: float = 5.0) -> np.ndarray:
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


@torch.inference_mode()
def predict_step_vels(net: RoleVelocityNet, items: list[dict], role: str, *, feat_key: str, thr: float, device: torch.device, cap_rhythm: bool = False) -> list[np.ndarray]:
    net.eval()
    lo_v, hi_v = (46, 118) if role == "drums" else ((48, 112) if role == "bass" else (46, 112))
    out_list = []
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


def eval_role(items: list[dict], role: str, pred_vels: list[np.ndarray]) -> dict:
    tp = fp = fn = 0
    w_miss = w_fp = missed_att = unnec_att = 0
    song_f1s, strong_m, busy_vels = [], [], []
    busy_exceeds = busy_bars = 0

    for it, vels in zip(items, pred_vels):
        steps = it["steps"]
        gen_all = set(steps)
        med = float(np.median(vels))
        gen_acc = {st for st, v in zip(steps, vels) if v > med}
        ref_acc = it["ref_acc_steps"]
        ref_all = it["ref_all_steps"]
        s_tp, s_fp, s_fn = len(ref_acc & gen_acc), len(gen_acc - ref_acc), len(ref_acc - gen_acc)
        tp += s_tp; fp += s_fp; fn += s_fn
        if (2 * s_tp + s_fp + s_fn) > 0:
            song_f1s.append(2 * s_tp / (2 * s_tp + s_fp + s_fn))
        for st in ref_acc - gen_acc:
            if st in gen_all: w_miss += 1
            else: missed_att += 1
        for st in gen_acc - ref_acc:
            if st in ref_all: w_fp += 1
            else: unnec_att += 1
        sb = [float(v) for st, v in zip(steps, vels) if (st % 16) in (0, 8)]
        ob = [float(v) for st, v in zip(steps, vels) if (st % 4) != 0]
        if sb and ob:
            strong_m.append(float(np.mean(sb) - np.mean(ob)))
        if role == "rhythm":
            for b in range(it["bars"]):
                if it["lead_onsets_bar"][b] >= 4:
                    bv = [float(v) for st, v in zip(steps, vels) if (st // 16) == b]
                    if bv:
                        busy_bars += 1
                        mv = float(np.mean(bv))
                        busy_vels.append(mv)
                        if mv > float(it["lead_bar_vels"][b]):
                            busy_exceeds += 1

    return {
        "n_songs": len(items),
        "macro_f1": round(float(np.mean(song_f1s)), 4) if song_f1s else 0.0,
        "micro_f1": round((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0, 4),
        "wrong_vel_total": int(w_miss + w_fp),
        "wrong_vel_miss": int(w_miss),
        "wrong_vel_fp": int(w_fp),
        "missed_attack_fixed": int(missed_att),
        "unnecessary_attack": int(unnec_att),
        "strong_minus_offbeat_vel": round(float(np.mean(strong_m)), 2) if strong_m else 0.0,
        "busy_lead_rhy_vel": round(float(np.mean(busy_vels)), 2) if busy_vels else None,
        "busy_lead_exceeds_rate": round(busy_exceeds / max(1, busy_bars), 4) if busy_bars else None,
    }


def calibrate_val_thr(net: RoleVelocityNet, val_items: list[dict], role: str, feat_key: str, device: torch.device) -> tuple[float, float]:
    best_t, best_f1 = 0.50, -1.0
    for thr in (0.36, 0.42, 0.48, 0.54, 0.60, 0.66):
        f1 = eval_role(val_items, role, predict_step_vels(net, val_items, role, feat_key=feat_key, thr=thr, device=device))["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = thr
    return best_t, best_f1


def train_role_v4(
    role: str,
    train_items: list[dict],
    val_items: list[dict],
    device: torch.device,
    *,
    seed: int,
    stages: list[tuple[int, float]],
    hidden: int = 64,
    dropout: float = 0.20,
    rank_w: float = 0.0,
) -> tuple[RoleVelocityNet, float, dict]:
    """Train zero-leak 32d cross-role RoleVelocityNet with optional pairwise accent-ranking margin loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    net = RoleVelocityNet(in_dim=VEL_FEATURES_V4, hidden=hidden, dropout=dropout).to(device)
    all_y = np.concatenate([it["y_acc"] for it in train_items])
    pos_rate = float(np.clip(all_y.mean(), 0.05, 0.95))
    pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    best_f1 = -1.0
    best_thr = 0.50
    best_ep = 0
    best_state = None
    tot_ep = 0
    history = []

    for st_i, (ep_n, lr) in enumerate(stages):
        if st_i > 0 and best_state is not None:
            net.load_state_dict(best_state)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=lr * 0.05)

        for ep in range(1, ep_n + 1):
            tot_ep += 1
            net.train()
            order = rng.permutation(len(train_items))
            for idx0 in range(0, len(train_items), 16):
                batch = [train_items[j] for j in order[idx0 : idx0 + 16]]
                B = len(batch)
                L = max(it["x_v4"].shape[0] for it in batch)
                x = np.zeros((B, L, VEL_FEATURES_V4), dtype=np.float32)
                ya = np.zeros((B, L), dtype=np.float32)
                yd = np.zeros((B, L), dtype=np.float32)
                m = np.zeros((B, L), dtype=np.float32)
                for i, it in enumerate(batch):
                    n = it["x_v4"].shape[0]
                    x[i, :n] = it["x_v4"]
                    ya[i, :n] = it["y_acc"]
                    yd[i, :n] = it["y_dv"]
                    m[i, :n] = 1.0
                xt = torch.from_numpy(x).to(device)
                yat = torch.from_numpy(ya).to(device)
                ydt = torch.from_numpy(yd).to(device)
                mt = torch.from_numpy(m).to(device)

                opt.zero_grad(set_to_none=True)
                logits, dv = net(xt)
                bce = F.binary_cross_entropy_with_logits(logits, yat, pos_weight=pos_w, reduction="none")
                l_acc = (bce * mt).sum() / mt.sum().clamp_min(1.0)
                l_dv = (F.smooth_l1_loss(dv, ydt, reduction="none") * mt).sum() / mt.sum().clamp_min(1.0)
                loss = l_acc + 0.05 * l_dv
                if rank_w > 0.0:
                    # Pairwise within-song ranking loss: accented steps should score strictly above non-accented steps!
                    rl_list = []
                    for i in range(B):
                        vi = mt[i] > 0.5
                        pos_l = logits[i][vi & (yat[i] > 0.5)]
                        neg_l = logits[i][vi & (yat[i] <= 0.5)]
                        if pos_l.numel() > 0 and neg_l.numel() > 0:
                            # Soft margin on mean/broadcast difference
                            diff = pos_l[:, None] - neg_l[None, :]
                            rl_list.append(F.softplus(0.6 - diff).mean())
                    if rl_list:
                        loss = loss + rank_w * torch.stack(rl_list).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep % 4 == 0 or ep == ep_n:
                thr, f1 = calibrate_val_thr(net, val_items, role, "x_v4", device)
                history.append({"epoch": tot_ep, "val_macro_f1": f1, "thr": thr})
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
                    best_ep = tot_ep
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    net.load_state_dict(best_state)
    net.eval()
    return net, best_thr, {
        "role": role, "seed": seed, "stages": stages, "best_epoch": best_ep,
        "hidden": hidden, "dropout": dropout, "rank_w": rank_w,
        "n_train": len(train_items), "n_val": len(val_items),
        "best_val_macro_f1": round(best_f1, 4), "best_thr": best_thr,
        "elapsed_s": round(elapsed, 2), "peak_vram_mb": round(peak_vram, 1),
        "history_tail": history[-4:],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] Device: {device}")
    planner = band_cover.load_planner(CLEAN_CKPT)
    with MANIFEST_CSV.open(encoding="utf-8-sig") as f:
        manifest_rows = list(csv.DictReader(f))

    t0 = time.perf_counter()
    data = extract_all_role_sequences(manifest_rows, planner)
    print(f"[Stage 2] Extracted in {time.perf_counter() - t0:.1f}s | songs={data['songs_processed']}")
    for sp in ("train", "val", "test"):
        print(f"  {sp}: " + ", ".join(f"{r}={len(data['seqs'][sp][r])}" for r in SUPPORTED_ROLES))

    # 1. Strict 4-way fixed comparison on SAME songs & attacks (thresholds calibrated ONLY on val!)
    v2_m, _ = load_velocity_models(V2_CKPT)
    v3_m, _ = load_velocity_models(V3_CKPT)
    for r in SUPPORTED_ROLES:
        v2_m[r] = v2_m[r].to(device).eval()
        v3_m[r] = v3_m[r].to(device).eval()

    four_way = {"val": {}, "test": {}, "val_calibrated_thresholds": {"v2_noleak": {}, "v3_noleak": {}}}
    for role in SUPPORTED_ROLES:
        t_v2, _ = calibrate_val_thr(v2_m[role], data["seqs"]["val"][role], role, "x_v2_nl", device)
        t_v3, _ = calibrate_val_thr(v3_m[role], data["seqs"]["val"][role], role, "x_v3", device)
        four_way["val_calibrated_thresholds"]["v2_noleak"][role] = t_v2
        four_way["val_calibrated_thresholds"]["v3_noleak"][role] = t_v3
        for sp in ("val", "test"):
            its = data["seqs"][sp][role]
            four_way[sp][role] = {
                "ModeE": eval_role(its, role, [it["orig_vels"] for it in its]),
                "v2_noleak": eval_role(its, role, predict_step_vels(v2_m[role], its, role, feat_key="x_v2_nl", thr=t_v2, device=device)),
                "v2_noleak_plus_cap": eval_role(its, role, predict_step_vels(v2_m[role], its, role, feat_key="x_v2_nl", thr=t_v2, device=device, cap_rhythm=True)),
                "v3_noleak": eval_role(its, role, predict_step_vels(v3_m[role], its, role, feat_key="x_v3", thr=t_v3, device=device)),
                "v3_noleak_plus_cap": eval_role(its, role, predict_step_vels(v3_m[role], its, role, feat_key="x_v3", thr=t_v3, device=device, cap_rhythm=True)),
            }
        print(f"  [4-way {role}] VAL: v2_nl={four_way['val'][role]['v2_noleak']['macro_f1']} | v3={four_way['val'][role]['v3_noleak']['macro_f1']} || "
              f"TEST(recomp): v2_nl={four_way['test'][role]['v2_noleak']['macro_f1']} | v3={four_way['test'][role]['v3_noleak']['macro_f1']}")

    # 2. Smoke test (3 ep, bass 48 songs)
    _, _, smoke_info = train_role_v4("bass", data["seqs"]["train"]["bass"][:48], data["seqs"]["val"]["bass"], device, seed=42, stages=[(3, 1.5e-3)])
    print(f"[Stage 2] Smoke done: {smoke_info['elapsed_s']}s VRAM={smoke_info['peak_vram_mb']}MB")

    # 3. Short ablation (24 ep, seed=42) per role: v4_bce (rank_w=0) vs v4_rank (rank_w=0.35)
    ablations = {}
    winners = {}
    for role in SUPPORTED_ROLES:
        ablations[role] = {}
        for tag, rw in [("v4_crossrole_bce", 0.0), ("v4_crossrole_rank", 0.35)]:
            net, thr, info = train_role_v4(
                role, data["seqs"]["train"][role], data["seqs"]["val"][role], device,
                seed=42, stages=[(24, 1.5e-3)], hidden=64, dropout=0.20, rank_w=rw,
            )
            ablations[role][tag] = info
            print(f"  [Ablation {role} {tag}] val_f1={info['best_val_macro_f1']} (thr={thr}) ep={info['best_epoch']} {info['elapsed_s']}s")
        best_tag = max(ablations[role], key=lambda k: ablations[role][k]["best_val_macro_f1"])
        ctrl_best_val = max(four_way["val"][role]["v2_noleak"]["macro_f1"], four_way["val"][role]["v3_noleak"]["macro_f1"])
        delta_val = ablations[role][best_tag]["best_val_macro_f1"] - ctrl_best_val
        winners[role] = {"best_ablation": best_tag, "rank_w": 0.35 if "rank" in best_tag else 0.0,
                         "ctrl_best_val": ctrl_best_val, "ablation_val": ablations[role][best_tag]["best_val_macro_f1"],
                         "delta_val": round(delta_val, 4), "promote_to_extended": delta_val > 0.002}
        print(f"  => {role} best ablation={best_tag} Δval={delta_val:+.4f} -> extend={winners[role]['promote_to_extended']}")

    # 4. Extended LR-decayed training (32 ep @ 1.5e-3 + 24 ep @ 3e-4) x 3 seeds (42, 101, 202) on promoted roles!
    extended = {}
    best_role_states = {}
    best_role_cfgs = {}
    best_role_thrs = {}
    role_decisions = {}

    for role in SUPPORTED_ROLES:
        if winners[role]["promote_to_extended"]:
            rw = winners[role]["rank_w"]
            seed_runs = {}
            s42_net = None
            s42_thr = 0.50
            for seed in (42, 101, 202):
                net, thr, info = train_role_v4(
                    role, data["seqs"]["train"][role], data["seqs"]["val"][role], device,
                    seed=seed, stages=[(32, 1.5e-3), (24, 3e-4)], hidden=64, dropout=0.20, rank_w=rw,
                )
                val_e = eval_role(data["seqs"]["val"][role], role, predict_step_vels(net, data["seqs"]["val"][role], role, feat_key="x_v4", thr=thr, device=device))
                val_ec = eval_role(data["seqs"]["val"][role], role, predict_step_vels(net, data["seqs"]["val"][role], role, feat_key="x_v4", thr=thr, device=device, cap_rhythm=True))
                test_e = eval_role(data["seqs"]["test"][role], role, predict_step_vels(net, data["seqs"]["test"][role], role, feat_key="x_v4", thr=thr, device=device))
                test_ec = eval_role(data["seqs"]["test"][role], role, predict_step_vels(net, data["seqs"]["test"][role], role, feat_key="x_v4", thr=thr, device=device, cap_rhythm=True))
                seed_runs[f"s{seed}"] = {"train": info, "val": val_e, "val_cap": val_ec, "test_recomp": test_e, "test_recomp_cap": test_ec}
                if seed == 42:
                    s42_net = net
                    s42_thr = thr
            val_f1s = [seed_runs[f"s{s}"]["val"]["macro_f1"] for s in (42, 101, 202)]
            tst_f1s = [seed_runs[f"s{s}"]["test_recomp"]["macro_f1"] for s in (42, 101, 202)]
            val_mean = float(np.mean(val_f1s))
            extended[role] = {
                "seed_runs": seed_runs,
                "val_3seed_mean_std": [round(val_mean, 4), round(float(np.std(val_f1s)), 4)],
                "test_recomp_3seed_mean_std": [round(float(np.mean(tst_f1s)), 4), round(float(np.std(tst_f1s)), 4)],
            }
            print(f"  [EXTENDED {role} 3-seed] VAL={val_mean:.4f}±{np.std(val_f1s):.4f} (ctrl={winners[role]['ctrl_best_val']}) | "
                  f"TEST(recomp)={np.mean(tst_f1s):.4f}±{np.std(tst_f1s):.4f}")
            if val_mean > winners[role]["ctrl_best_val"] + 0.002:
                best_role_states[role] = {k: v.cpu() for k, v in s42_net.state_dict().items()}
                best_role_cfgs[role] = {"in_dim": VEL_FEATURES_V4, "hidden": 64, "source": "v4_crossrole_s42"}
                best_role_thrs[role] = s42_thr
                role_decisions[role] = "use_v4_crossrole"
                continue
        # Fallback to best existing zero-leak role (v3_noleak vs v2_noleak on VAL — never forcing a regressing role!)
        if four_way["val"][role]["v3_noleak"]["macro_f1"] >= four_way["val"][role]["v2_noleak"]["macro_f1"]:
            best_role_states[role] = {k: v.cpu() for k, v in v3_m[role].state_dict().items()}
            best_role_cfgs[role] = {"in_dim": VEL_FEATURES_V3, "hidden": 64, "source": "v3_noleak_s42"}
            best_role_thrs[role] = four_way["val_calibrated_thresholds"]["v3_noleak"][role]
            role_decisions[role] = "keep_v3_noleak"
        else:
            best_role_states[role] = {k: v.cpu() for k, v in v2_m[role].state_dict().items()}
            best_role_cfgs[role] = {"in_dim": VEL_FEATURES, "hidden": 48, "source": "v2_noleak_fallback"}
            best_role_thrs[role] = four_way["val_calibrated_thresholds"]["v2_noleak"][role]
            role_decisions[role] = "keep_v2_noleak"

    # Save modular per-role best checkpoint (ONLY contains roles that won on VAL!)
    mod_ckpt = OUT / "role_velocity_v4_modular_s42.pt"
    torch.save({
        "in_dim": VEL_FEATURES_V4,
        "hidden": 64,
        "feature_version": "v4_modular_zero_leak",
        "role_configs": best_role_cfgs,
        "models": best_role_states,
        "meta": {
            "thresholds": best_role_thrs,
            "role_decisions": role_decisions,
            "pop909_piano_used": False,
            "reference_velocity_leakage": False,
        },
    }, mod_ckpt)

    const_summary = {}
    for role in SUPPORTED_ROLES:
        vals = [x["strong_beat_f1"] for x in data["const_vel_eval"] if x["role"] == role]
        const_summary[role] = {"n_songs": len(vals), "mean_strong_beat_f1": round(float(np.mean(vals)), 4) if vals else None}

    report = {
        "pop909_piano_used": False,
        "reference_velocity_leakage": False,
        "songs_processed": data["songs_processed"],
        "four_way_fixed_comparison": four_way,
        "smoke": smoke_info,
        "ablations": ablations,
        "role_promotion_summary": winners,
        "extended_3seed": extended,
        "modular_role_decisions": role_decisions,
        "modular_checkpoint": str(mod_ckpt),
        "modular_checkpoint_sha256": sha256_file(mod_ckpt),
        "constant_velocity_rhythmic_metrics": const_summary,
    }
    (OUT / "stage2_accent_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 2] Modular decisions: {role_decisions} | ckpt sha256={report['modular_checkpoint_sha256'][:12]}")


if __name__ == "__main__":
    main()
