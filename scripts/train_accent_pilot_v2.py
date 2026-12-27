"""Stage 3 Role-Based Velocity / Accent GPU Pilot (arrangement_quality_v2):
- Uses ONLY clean group-disjoint local starock multi-track band MIDIs (drums, rhythm guitar, bass)
  with genuinely variable velocity (NEVER uses POP909 piano velocity as drum/guitar/bass targets).
- Keeps Mode E's generated note onset steps, pitches, durations, and riff core 100% FIXED.
- Trains a compact RoleVelocityNet per supported role on RTX 5070 GPU (smoke -> pilot -> val threshold calibration).
- Compares on held-out group-disjoint test split:
    1) Mode E (legacy velocities),
    2) Simple strong-beat metric rule,
    3) Learned RoleVelocityNet.
- Reports separately per role:
    - Velocity Accent F1 (ONLY on variable-velocity reference roles),
    - 3-bucket error counts (right_step_wrong_velocity, missed_accent_attack, unnecessary_accent_attack),
    - Rhythmic beat-accent F1 separately on constant-velocity roles,
    - Guardrails (bass-kick strong-beat alignment & lead space).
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
from mido import MidiFile, tempo2bpm

from songgen.cover import band_cover
from songgen.cover import cohesive_band as cb
from songgen.cover import source_aware as sa
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony, track_pitch_events
from songgen.cover.pilot_data import read_parts
from songgen.cover.velocity_accent import (
    SUPPORTED_ROLES,
    VEL_FEATURES,
    RoleVelocityNet,
    apply_role_velocity_models,
    build_role_attack_features,
    extract_source_role_velocity_map,
)

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
OUT = H / "outputs/arrangement_quality_v2"
A_OUT = OUT / "accent_pilot"
SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_role_training_sequences(manifest_rows: list[dict], planner, *, max_train: int = 240, max_eval: int = 80, bars_cap: int = 16) -> dict:
    """Generate fixed Mode E attack grids on clean starock songs and extract per-role velocity targets."""
    seqs = {sp: {r: [] for r in SUPPORTED_ROLES} for sp in ("train", "val", "test")}
    const_vel_eval_songs = []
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

            e_notes, e_rep = cb.build_cohesive_mode_e(
                a_notes, chords, levels, flat, lead_bars, win_lead, "metal", total_bars,
                full_song=False, counts=bar_cnts,
            )
            tiers = e_rep["tiers"]
            src_map = extract_source_role_velocity_map(src_mid, win_parts, lead_key, 1, total_bars)
        except Exception:
            continue

        counts[sp] += 1
        # Collect per-role attack sequences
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
                if sp == "test":
                    src_steps = set(src_info["by_step"].keys())
                    r_rhy = {s for s in src_steps if s % 4 == 0}
                    g_rhy = {s for s in steps if s % 4 == 0}
                    if r_rhy or g_rhy:
                        const_vel_eval_songs.append({"role": role, "f1": 2 * len(r_rhy & g_rhy) / (len(r_rhy) + len(g_rhy))})
                continue

            # Build features & targets (ONLY on variable-velocity reference roles!)
            # Note: during training, we drop direct source-accent leakage (src_is_accent & src_vel_z) with p=0.35
            # so the model generalizes cleanly when source accent is noisy or sparse!
            x = build_role_attack_features(steps, kinds, src_info, levels, tiers)
            src_by_step = src_info["by_step"]
            y_acc = np.array([1.0 if (st in src_by_step and src_by_step[st][1] > 0.5) else 0.0 for st in steps], dtype=np.float32)
            y_dv = np.array([float(np.clip(src_by_step[st][0] * 8.0, -16.0, 16.0)) if st in src_by_step else -4.0 for st in steps], dtype=np.float32)
            ref_acc_steps = {st for st, (_, acc) in src_by_step.items() if acc > 0.5}
            ref_all_steps = set(src_by_step.keys())
            seqs[sp][role].append({
                "cid": row["composition_id"],
                "x": x,
                "y_acc": y_acc,
                "y_dv": y_dv,
                "steps": steps,
                "orig_vels": orig_vels,
                "ref_acc_steps": ref_acc_steps,
                "ref_all_steps": ref_all_steps,
                "lead_bars": lead_bars,
            })
    return {"seqs": seqs, "songs_processed": dict(counts), "const_vel_test_rhythmic": const_vel_eval_songs}


def eval_velocity_predictions(seq_list: list[dict], role: str, pred_vels_list: list[np.ndarray]) -> dict:
    """Compute velocity accent F1 and exact 3-bucket error counts (right_step_wrong_vel, missed_attack, unnecessary_attack)."""
    tp = fp = fn = 0
    err_wrong_vel_miss = err_wrong_vel_fp = err_missed_absent = err_unnec_absent = 0
    song_f1s = []
    lead_busy_vels = []

    for item, vels in zip(seq_list, pred_vels_list):
        steps = item["steps"]
        gen_all = set(steps)
        med = float(np.median(vels))
        gen_acc = {st for st, v in zip(steps, vels) if v > med}
        ref_acc = item["ref_acc_steps"]
        ref_all = item["ref_all_steps"]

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
                err_wrong_vel_miss += 1
            else:
                err_missed_absent += 1
        for st in gen_acc - ref_acc:
            if st in ref_all:
                err_wrong_vel_fp += 1
            else:
                err_unnec_absent += 1

        if role == "rhythm":
            lb = item["lead_bars"]
            bv = [float(v) for st, v in zip(steps, vels) if (st // 16) < len(lb) and lb[st // 16]]
            if bv:
                lead_busy_vels.append(float(np.mean(bv)))

    micro_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    return {
        "n_songs": len(seq_list),
        "macro_accent_f1": round(float(np.mean(song_f1s)), 4) if song_f1s else None,
        "micro_accent_f1": round(micro_f1, 4) if micro_f1 is not None else None,
        "tp": tp, "fp": fp, "fn": fn,
        "error_buckets": {
            "right_step_wrong_velocity_missed": err_wrong_vel_miss,
            "right_step_wrong_velocity_fp": err_wrong_vel_fp,
            "missed_accent_attack_absent": err_missed_absent,
            "unnecessary_accent_attack_absent_in_ref": err_unnec_absent,
        },
        "mean_rhythm_vel_on_active_lead_bars": round(float(np.mean(lead_busy_vels)), 2) if lead_busy_vels else None,
    }


def simple_strong_beat_vels(seq_list: list[dict], role: str) -> list[np.ndarray]:
    """Simple baseline rule: emphasize strong beats (0, 8 for bass/rhythm; 0, 4, 8, 12 for drums)."""
    strong = {0, 4, 8, 12} if role == "drums" else {0, 8}
    out = []
    for item in seq_list:
        vs = np.array([104.0 if (st % 16) in strong else 76.0 for st in item["steps"]], dtype=np.float32)
        out.append(vs)
    return out


def predict_vels_with_model(model: RoleVelocityNet, seq_list: list[dict], threshold: float, device: torch.device) -> list[np.ndarray]:
    model.eval()
    out = []
    with torch.inference_mode():
        for item in seq_list:
            x = torch.from_numpy(item["x"]).unsqueeze(0).to(device)
            logits, deltas = model(x)
            probs = torch.sigmoid(logits[0]).cpu().numpy()
            dvels = deltas[0].cpu().numpy()
            orig = item["orig_vels"]
            med = float(np.median(orig))
            pred = np.zeros_like(orig)
            for i, (p, dv, ov) in enumerate(zip(probs, dvels, orig)):
                if p >= threshold:
                    pred[i] = np.clip(max(med + 4.0, ov + 0.5 * dv + 6.0 * (p - threshold)), 46.0, 118.0)
                else:
                    pred[i] = np.clip(min(med - 2.0, ov + 0.5 * dv - 6.0 * (threshold - p)), 46.0, 118.0)
            out.append(pred)
    return out


def train_single_role(role: str, train_seqs: list[dict], val_seqs: list[dict], device: torch.device, *, epochs: int = 24) -> tuple[RoleVelocityNet, float, dict]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model = RoleVelocityNet(in_dim=VEL_FEATURES, hidden=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pos_cnt = sum(float(item["y_acc"].sum()) for item in train_seqs)
    tot_cnt = sum(len(item["y_acc"]) for item in train_seqs)
    pos_weight = torch.tensor([max(1.0, min(6.0, (tot_cnt - pos_cnt) / max(1.0, pos_cnt)))], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    t0 = time.perf_counter()
    best_f1 = -1.0
    best_state = deepcopy(model.state_dict())
    best_thr = 0.50
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(train_seqs))
        ep_loss = 0.0
        for idx in order:
            item = train_seqs[int(idx)]
            x_np = item["x"].copy()
            # Drop source-velocity cues on 25% of training sequences so metric/energy/riff features stay informative
            if np.random.rand() < 0.25:
                x_np[:, 8:11] = 0.0
            x = torch.from_numpy(x_np).unsqueeze(0).to(device)
            ya = torch.from_numpy(item["y_acc"]).unsqueeze(0).to(device)
            yd = torch.from_numpy(item["y_dv"]).unsqueeze(0).to(device)

            logits, dvels = model(x)
            loss_bce = F.binary_cross_entropy_with_logits(logits, ya, pos_weight=pos_weight)
            loss_reg = F.smooth_l1_loss(dvels, yd) * 0.05
            loss = loss_bce + loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())

        # Quick val F1 sweep over thresholds
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
            pvs = predict_vels_with_model(model, val_seqs, thr, device)
            ev = eval_velocity_predictions(val_seqs, role, pvs)
            f1 = ev["macro_accent_f1"] or 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_state = deepcopy(model.state_dict())
                best_thr = thr
                best_ep = ep

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        vram_mb = 0.0
    elapsed = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()
    return model, best_thr, {
        "role": role,
        "params": n_params,
        "train_songs": len(train_seqs),
        "val_songs": len(val_seqs),
        "epochs": epochs,
        "best_epoch": best_ep,
        "best_val_threshold": best_thr,
        "best_val_macro_f1": round(best_f1, 4),
        "elapsed_s": elapsed,
        "peak_vram_mb": vram_mb,
    }


def main() -> int:
    A_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Accent Pilot] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    with (OUT / "accent_role_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    planner = band_cover.load_planner(CLEAN_CKPT)
    data = extract_role_training_sequences(manifest, planner, max_train=240, max_eval=80, bars_cap=16)
    seqs = data["seqs"]
    print("Extracted variable-velocity sequences:", {sp: {r: len(seqs[sp][r]) for r in SUPPORTED_ROLES} for sp in ("train", "val", "test")}, flush=True)

    trained_states = {}
    thresholds = {}
    role_reports = {}
    enabled_roles = []

    for role in SUPPORTED_ROLES:
        tr_s, va_s, te_s = seqs["train"][role], seqs["val"][role], seqs["test"][role]
        if len(tr_s) < 25 or len(va_s) < 8 or len(te_s) < 8:
            role_reports[role] = {
                "status": "insufficient_variable_velocity_data_kept_mode_e",
                "counts": {"train": len(tr_s), "val": len(va_s), "test": len(te_s)},
            }
            continue

        # Baselines on val & test
        val_mode_e = eval_velocity_predictions(va_s, role, [x["orig_vels"] for x in va_s])
        val_metric = eval_velocity_predictions(va_s, role, simple_strong_beat_vels(va_s, role))

        model, thr, train_info = train_single_role(role, tr_s, va_s, device, epochs=24)
        val_learned = eval_velocity_predictions(va_s, role, predict_vels_with_model(model, va_s, thr, device))

        test_mode_e = eval_velocity_predictions(te_s, role, [x["orig_vels"] for x in te_s])
        test_metric = eval_velocity_predictions(te_s, role, simple_strong_beat_vels(te_s, role))
        test_learned = eval_velocity_predictions(te_s, role, predict_vels_with_model(model, te_s, thr, device))

        beats_both_val = (
            (val_learned["macro_accent_f1"] or 0.0) > (val_mode_e["macro_accent_f1"] or 0.0) + 0.005
            and (val_learned["macro_accent_f1"] or 0.0) > (val_metric["macro_accent_f1"] or 0.0) + 0.005
        )
        if beats_both_val:
            enabled_roles.append(role)
            trained_states[role] = {k: v.cpu() for k, v in model.state_dict().items()}
            thresholds[role] = thr

        role_reports[role] = {
            "status": "trained_and_selected" if beats_both_val else "trained_below_baseline_kept_mode_e",
            "train_info": train_info,
            "val": {"mode_e_legacy": val_mode_e, "simple_metric_rule": val_metric, "learned_role_vel": val_learned},
            "test": {"mode_e_legacy": test_mode_e, "simple_metric_rule": test_metric, "learned_role_vel": test_learned},
        }
        print(
            f"  [{role:6s}] VAL macro F1: ModeE={val_mode_e['macro_accent_f1']} | MetricRule={val_metric['macro_accent_f1']} | Learned={val_learned['macro_accent_f1']} "
            f"|| TEST: ModeE={test_mode_e['macro_accent_f1']} | MetricRule={test_metric['macro_accent_f1']} | Learned={test_learned['macro_accent_f1']} "
            f"-> {'SELECTED' if beats_both_val else 'KEPT MODE E'}",
            flush=True,
        )

    ckpt_path = A_OUT / "role_velocity_v2.pt"
    ckpt_sha = None
    if trained_states:
        torch.save({
            "in_dim": VEL_FEATURES,
            "hidden": 48,
            "models": trained_states,
            "meta": {"enabled_roles": enabled_roles, "thresholds": thresholds, "seed": SEED},
        }, ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)

    # Constant-velocity rhythmic attack F1 summary on test
    const_by_role = defaultdict(list)
    for item in data["const_vel_test_rhythmic"]:
        const_by_role[item["role"]].append(item["f1"])
    const_summary = {r: {"n_songs": len(v), "mean_rhythmic_beat_f1": round(float(np.mean(v)), 4)} for r, v in const_by_role.items()}

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": SEED,
        "pop909_piano_used": False,
        "songs_processed": data["songs_processed"],
        "enabled_roles": enabled_roles,
        "checkpoint": str(ckpt_path) if ckpt_sha else None,
        "checkpoint_sha256": ckpt_sha,
        "thresholds": thresholds,
        "role_reports": role_reports,
        "constant_velocity_test_rhythmic_beat_f1": const_summary,
    }
    (A_OUT / "accent_pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== ACCENT PILOT COMPLETE ===")
    print("Enabled roles:", enabled_roles, "ckpt_sha:", ckpt_sha)
    print("Constant-velocity rhythmic F1:", json.dumps(const_summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
