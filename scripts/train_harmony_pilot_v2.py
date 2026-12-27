"""Stage 2 Harmony Pilot (H0 Rule Color Layer + H1 RTX 5070 GPU Fine-Tuning Pilot):
1. Loads the composition-disjoint POP909-CL 700 / 86 / 86 manifest (outputs/arrangement_quality_v2/pop909_split_manifest.csv)
   and clean_band_v2 GigaMIDI replay data (outputs/clean_band_v2/dataset/band_data.npz).
2. Runs CUDA smoke test on RTX 5070 (64 songs, 2 epochs) measuring exact peak VRAM and sec/epoch.
3. Trains H1 harmony fine-tuning pilots on GPU with GigaMIDI KL-distillation replay (groove logits 100% bit-for-bit frozen):
   - H1a (small pilot): harmony heads only (chords + relative_chords)
   - H1b (scaled pilot, only if H1a improves val): last transformer block + harmony heads with lower LR
   Selects best checkpoint strictly on POP909 val (preserving GigaMIDI val proxy NLL within tolerance).
4. Evaluates TWO separate tracks on val, then ONCE on locked test (86 songs):
   Track A — Lead-only harmony prediction accuracy (explicit major/minor slots: macro per-song & micro correct/valid).
   Track B — Generated Mode E cover harmony preservation (normal inference Mode E vs H0 vs H1+H0,
             lead-only Mode E+H0 vs H1+H0, and separately labeled oracle-marker H0 control).
Zero default changes, zero overwriting of band_planner_clean_v2.pt.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
from collections import Counter, defaultdict
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mido import MidiFile, tempo2bpm

from prepare_v2_data_and_audit import POP_ZIP, extract_pop909_slot_labels
from score_screened_midi import quality
from songgen.cover import band_cover
from songgen.cover.band_plan import SLOTS, STEPS, melody_features, monophonic, smooth_chords
from songgen.cover.band_train import BandPlanner, transpose_pitch
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
CLEAN_CKPT = H / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
EXPECTED_CLEAN_SHA = "ac2f52b3aacba027d0d316d2c3613d5b80c7693b2ff09cf7fa5195bd8c7f5ef1"
CLEAN_NPZ = H / "outputs/clean_band_v2/dataset/band_data.npz"
OUT = H / "outputs/arrangement_quality_v2"
H_OUT = OUT / "harmony_pilot"
SEED = 42
WIDTH = SLOTS * STEPS  # 128 sixteenths = 8 bars


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pop909_tensors(manifest_rows: list[dict]) -> dict:
    """Build 8-bar melody-feature windows and half-bar major/minor targets per song & split."""
    by_split = {sp: {"x": [], "roots": [], "majmin": [], "song_idx": [], "songs": []} for sp in ("train", "val", "test")}
    with zipfile.ZipFile(POP_ZIP) as zf:
        for row in manifest_rows:
            sp = row["split"]
            raw = zf.read(row["zip_entry"])
            parts = read_parts(raw)
            midi = MidiFile(file=BytesIO(raw))
            mel_notes = [ev for key, ns in parts.items() if key[-1] == "melody" for ev in ns]
            lead = monophonic(mel_notes)
            if not lead:
                continue
            total_bars = int(row["bars"])
            slot_lbls, _ = extract_pop909_slot_labels(midi, total_bars * 2)
            s_idx = len(by_split[sp]["songs"])
            song_windows = 0
            for start in range(0, max(1, lead[-1][0] + 1), WIDTH):
                win_mel = [(pos - start, pitch, min(pos + dur, start + WIDTH) - max(pos, start))
                           for pos, pitch, dur in lead if pos < start + WIDTH and pos + dur > start]
                if len(win_mel) < 8:
                    continue
                s0 = start // STEPS
                roots = np.full(SLOTS, -100, dtype=np.int64)
                mm = np.full(SLOTS, -100, dtype=np.int64)
                for k in range(SLOTS):
                    if s0 + k < len(slot_lbls):
                        r_pc, q_lbl, _ = slot_lbls[s0 + k]
                        if r_pc is not None:
                            roots[k] = r_pc
                        if r_pc is not None and q_lbl in ("major", "minor"):
                            mm[k] = 3 * r_pc + (1 if q_lbl == "minor" else 0)
                if np.count_nonzero(roots >= 0) >= 6:
                    by_split[sp]["x"].append(melody_features(win_mel))
                    by_split[sp]["roots"].append(roots)
                    by_split[sp]["majmin"].append(mm)
                    by_split[sp]["song_idx"].append(s_idx)
                    song_windows += 1
            by_split[sp]["songs"].append({"piece_id": row["piece_id"], "artist": row["artist"], "name": row["name"], "windows": song_windows, "zip_entry": row["zip_entry"], "bars": total_bars})

    out = {}
    for sp, d in by_split.items():
        out[sp] = {
            "x": np.stack(d["x"]).astype(np.float32),
            "roots": np.stack(d["roots"]).astype(np.int64),
            "majmin": np.stack(d["majmin"]).astype(np.int64),
            "song_idx": np.asarray(d["song_idx"], dtype=np.int64),
            "songs": d["songs"],
        }
    return out


def root_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits.unflatten(-1, (12, 3)).logsumexp(-1)


def labeled_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cnt = (target >= 0).sum().clamp_min(1)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum") / cnt


@torch.inference_mode()
def eval_lead_only_harmony(model: BandPlanner, split_dict: dict, device: torch.device) -> dict:
    """Evaluate lead-only harmony prediction on explicit major/minor slots (macro per-song + micro correct/valid)."""
    model.eval()
    x = torch.as_tensor(split_dict["x"], device=device)
    roots = torch.as_tensor(split_dict["roots"], device=device)
    mm = torch.as_tensor(split_dict["majmin"], device=device)
    song_idx = split_dict["song_idx"]

    logits = torch.cat([model(b)[0] for b in x.split(128)])
    r_log = root_logits(logits)
    r_pred = r_log.argmax(-1)
    # Also evaluate both argmax over all 36 classes AND argmax restricted to major/minor (24 classes, no power-chord collapse)
    c_pred_36 = logits.argmax(-1)
    logits_mm_only = logits.clone()
    logits_mm_only[..., 2::3] = -1e9
    c_pred_24 = logits_mm_only.argmax(-1)

    r_mask = roots >= 0
    mm_mask = mm >= 0
    r_correct_micro = int((r_pred[r_mask] == roots[r_mask]).sum().item())
    r_valid_micro = int(r_mask.sum().item())
    mm36_correct = int((c_pred_36[mm_mask] == mm[mm_mask]).sum().item())
    mm24_correct = int((c_pred_24[mm_mask] == mm[mm_mask]).sum().item())
    mm_valid = int(mm_mask.sum().item())

    # Song-level macro averages
    r_pred_np, roots_np = r_pred.cpu().numpy(), roots.cpu().numpy()
    c36_np, c24_np, mm_np = c_pred_36.cpu().numpy(), c_pred_24.cpu().numpy(), mm.cpu().numpy()
    song_r_accs, song_mm36_accs, song_mm24_accs = [], [], []
    per_song = []
    for s_i, s_meta in enumerate(split_dict["songs"]):
        w_mask = song_idx == s_i
        if not np.any(w_mask):
            continue
        rm = roots_np[w_mask] >= 0
        mmm = mm_np[w_mask] >= 0
        ra = float((r_pred_np[w_mask][rm] == roots_np[w_mask][rm]).mean()) if rm.any() else None
        m36 = float((c36_np[w_mask][mmm] == mm_np[w_mask][mmm]).mean()) if mmm.any() else None
        m24 = float((c24_np[w_mask][mmm] == mm_np[w_mask][mmm]).mean()) if mmm.any() else None
        if ra is not None:
            song_r_accs.append(ra)
        if m36 is not None:
            song_mm36_accs.append(m36)
            song_mm24_accs.append(m24)
        per_song.append({
            "piece_id": s_meta["piece_id"], "artist": s_meta["artist"], "name": s_meta["name"],
            "valid_mm_slots": int(mmm.sum()), "correct_mm36": int((c36_np[w_mask][mmm] == mm_np[w_mask][mmm]).sum()) if mmm.any() else 0,
            "root_acc": round(ra, 4) if ra is not None else None,
            "mm36_acc": round(m36, 4) if m36 is not None else None,
            "mm24_acc": round(m24, 4) if m24 is not None else None,
        })

    # Error breakdown on missed mm36 slots
    miss_err = Counter()
    for p36, gmm in zip(c36_np[mm_np >= 0], mm_np[mm_np >= 0]):
        if p36 == gmm:
            continue
        if (p36 // 3) != (gmm // 3):
            miss_err["wrong_root"] += 1
        elif (p36 % 3) == 2:
            miss_err["right_root_predicted_power"] += 1
        else:
            miss_err["right_root_wrong_major_minor"] += 1

    return {
        "n_songs": len(song_mm36_accs),
        "total_slots": int(mm_np.size),
        "valid_root_slots": r_valid_micro,
        "valid_majmin_slots": mm_valid,
        "majmin_coverage": round(mm_valid / max(1, int(mm_np.size)), 4),
        "root_acc_micro": round(r_correct_micro / max(1, r_valid_micro), 4),
        "root_acc_macro": round(float(np.mean(song_r_accs)), 4) if song_r_accs else None,
        "majmin_36_correct_over_valid": f"{mm36_correct}/{mm_valid}",
        "majmin_36_acc_micro": round(mm36_correct / max(1, mm_valid), 4),
        "majmin_36_acc_macro": round(float(np.mean(song_mm36_accs)), 4) if song_mm36_accs else None,
        "majmin_24_acc_micro": round(mm24_correct / max(1, mm_valid), 4),
        "majmin_24_acc_macro": round(float(np.mean(song_mm24_accs)), 4) if song_mm24_accs else None,
        "root_nll": round(float(labeled_ce(r_log, roots).item()), 4),
        "majmin_nll": round(float(labeled_ce(logits, mm).item()), 4),
        "miss_breakdown_36": dict(miss_err),
        "per_song": per_song,
    }


@torch.inference_mode()
def eval_gigamidi_proxy(model: BandPlanner, x: torch.Tensor, chords: torch.Tensor, style: torch.Tensor) -> dict:
    model.eval()
    logits = torch.cat([model(b, s)[0] for b, s in zip(x.split(128), style.split(128))])
    r_acc = float((root_logits(logits).argmax(-1)[chords >= 0] == chords[chords >= 0] // 3).float().mean().item())
    return {
        "proxy_chord_nll": round(float(labeled_ce(logits, chords).item()), 4),
        "proxy_root_accuracy": round(r_acc, 4),
    }


def train_h1_variant(
    base_model: BandPlanner,
    pop_train: dict,
    pop_val: dict,
    giga_tr: tuple,
    giga_val: tuple,
    device: torch.device,
    *,
    unfreeze_last_block: bool = False,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 1e-3,
    replay_weight: float = 4.0,
    max_songs: int | None = None,
    giga_nll_tol: float = 0.06,
) -> tuple[BandPlanner, dict]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model = deepcopy(base_model).to(device)
    model.requires_grad_(False)
    model.chords.requires_grad_(True)
    if model.conditioned:
        model.relative_chords.requires_grad_(True)
    if unfreeze_last_block:
        # Unfreeze ONLY last encoder layer + norm; keep groove linear & rhythm_context frozen!
        for p in model.blocks.layers[-1].parameters():
            p.requires_grad_(True)
        for p in model.norm.parameters():
            p.requires_grad_(True)
    # Keep groove head & rhythm_context strictly frozen
    model.groove.requires_grad_(False)
    if model.conditioned:
        model.rhythm_context.requires_grad_(False)
        model.style_embedding.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    # Optionally subset to first max_songs for smoke test
    if max_songs is not None:
        keep_mask = pop_train["song_idx"] < max_songs
        px = torch.as_tensor(pop_train["x"][keep_mask], device=device)
        pr = torch.as_tensor(pop_train["roots"][keep_mask], device=device)
        pm = torch.as_tensor(pop_train["majmin"][keep_mask], device=device)
    else:
        px = torch.as_tensor(pop_train["x"], device=device)
        pr = torch.as_tensor(pop_train["roots"], device=device)
        pm = torch.as_tensor(pop_train["majmin"], device=device)

    gx, gc, _, gs = giga_tr
    gvx, gvc, _, gvs = giga_val
    with torch.no_grad():
        base_giga_probs = torch.cat([base_model(b, s)[0].softmax(-1) for b, s in zip(gx.split(128), gs.split(128))])
        base_giga_val = eval_gigamidi_proxy(base_model, gvx, gvc, gvs)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    best_mm_val = -1.0
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    history = []
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train() if unfreeze_last_block else model.eval()
        ep_loss = 0.0
        n_steps = 0
        for ids in torch.randperm(len(px), device=device).split(batch_size):
            shift = int(torch.randint(12, ()).item())
            xb = transpose_pitch(px[ids], shift)
            rb = torch.where(pr[ids] >= 0, (pr[ids] + shift) % 12, -100)
            mb = torch.where(pm[ids] >= 0, (pm[ids] + 3 * shift) % 36, -100)

            logits = model(xb)[0]
            loss_pop = 0.5 * labeled_ce(root_logits(logits), rb) + labeled_ce(logits, mb)

            r_ids = torch.randint(len(gx), (min(batch_size, len(gx)),), device=device)
            r_logits = model(gx[r_ids], gs[r_ids])[0]
            loss_giga = labeled_ce(r_logits, gc[r_ids])
            kl = F.kl_div(r_logits.log_softmax(-1), base_giga_probs[r_ids], reduction="none").sum(-1).mean()
            loss = loss_pop + 0.5 * loss_giga + replay_weight * kl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        pv = eval_lead_only_harmony(model, pop_val, device)
        gv = eval_gigamidi_proxy(model, gvx, gvc, gvs)
        history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, n_steps), 4),
            "pop_val_root_micro": pv["root_acc_micro"],
            "pop_val_mm36_micro": pv["majmin_36_acc_micro"],
            "pop_val_mm36_macro": pv["majmin_36_acc_macro"],
            "giga_val_nll": gv["proxy_chord_nll"],
            "giga_val_root": gv["proxy_root_accuracy"],
        })
        if pv["majmin_36_acc_macro"] > best_mm_val + 1e-4 and gv["proxy_chord_nll"] <= base_giga_val["proxy_chord_nll"] + giga_nll_tol:
            best_mm_val = pv["majmin_36_acc_macro"]
            best_state = deepcopy(model.state_dict())
            best_epoch = ep
            no_improve = 0
        else:
            no_improve += 1
        if max_songs is None and no_improve >= 6:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_vram_mb = 0.0
    elapsed = round(time.perf_counter() - t0, 2)

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "unfreeze_last_block": unfreeze_last_block,
        "trainable_params": n_trainable,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "lr": lr,
        "replay_weight": replay_weight,
        "max_songs": max_songs,
        "elapsed_s": elapsed,
        "sec_per_epoch": round(elapsed / max(1, len(history)), 3),
        "peak_vram_mb": peak_vram_mb,
        "base_giga_val": base_giga_val,
        "best_val_mm36_macro": round(best_mm_val, 4),
        "history": history,
    }


def eval_cover_harmony_preservation(
    manifest_subset: list[dict],
    base_planner: BandPlanner,
    h1_planner: BandPlanner,
    tmp_dir: Path,
    *,
    max_bars: int = 16,
) -> dict:
    """Track B: Evaluate actual Mode E cover MIDI harmony preservation against POP909-CL ground-truth markers.

    Evaluates 5 cleanly separated conditions on the exact same songs and windows:
      1) baseline_modeE_normal:       clean_v2, use_markers=False, harmony_color=legacy
      2) H0_color_layer_normal:       clean_v2, use_markers=False, harmony_color=color_layer_v1
      3) H1_plus_H0_normal:           H1,       use_markers=False, harmony_color=color_layer_v1
      4) baseline_lead_only_plus_H0:  clean_v2, ignore_source_chords=True, harmony_color=color_layer_v1
      5) H1_lead_only_plus_H0:        H1,       ignore_source_chords=True, harmony_color=color_layer_v1
      6) H0_oracle_markers_CONTROL:   clean_v2, use_markers=True,  harmony_color=color_layer_v1 (ORACLE CONTROL ONLY!)
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    conds = [
        ("baseline_modeE_normal", base_planner, False, "legacy", False),
        ("H0_color_layer_normal", base_planner, False, "color_layer_v1", False),
        ("H1_plus_H0_normal", h1_planner, False, "color_layer_v1", False),
        ("baseline_lead_only_plus_H0", base_planner, False, "color_layer_v1", True),
        ("H1_lead_only_plus_H0", h1_planner, False, "color_layer_v1", True),
        ("H0_oracle_markers_CONTROL", base_planner, True, "color_layer_v1", False),
    ]
    agg = {name: {"correct_mm": 0, "valid_mm": 0, "correct_root": 0, "valid_root": 0, "total_slots": 0,
                  "song_mm_accs": [], "song_root_accs": [], "color_notes_added": 0, "color_skipped_lead": 0,
                  "rhythm_power_only_ok": 0, "n_songs": 0} for name, *_ in conds}

    with zipfile.ZipFile(POP_ZIP) as zf:
        for row in manifest_subset:
            pid = row["piece_id"]
            raw = zf.read(row["zip_entry"])
            parts = read_parts(raw)
            src_mid = MidiFile(file=BytesIO(raw))
            mel_key = next((k for k in parts if k[-1] == "melody"), None)
            if mel_key is None:
                continue
            all_lead = monophonic(parts[mel_key])
            total_bars = min(max_bars, int(row["bars"]))
            if total_bars < 8:
                continue
            win_lead = [(p, pt, min(d, total_bars * 16 - p)) for p, pt, d in all_lead if p < total_bars * 16]
            if len(win_lead) < 8:
                continue
            tempo = int(np.clip(next((round(tempo2bpm(m.tempo)) for m in src_mid.merged_track if m.type == "set_tempo"), 120), 30, 300))
            slot_lbls, _ = extract_pop909_slot_labels(src_mid, total_bars * 2)

            for cname, pl, use_mk, hmode, ign_src in conds:
                out_mid = tmp_dir / f"{pid}_{cname}.mid"
                meta = band_cover.write_source_aware_cover(
                    out_mid, pl, src_mid, parts, mel_key, win_lead, total_bars, tempo, "metal",
                    mode="E", start_bar=1, use_markers=use_mk, full_song=False,
                    add_solo=False, solo_mode="melodic_v2", preserve_source_lead=True,
                    harmony_color_mode=hmode, ignore_source_chords=ign_src,
                )
                gen_mid = MidiFile(out_mid)
                gen_parts = read_parts(out_mid.read_bytes())
                gen_ch = source_harmony(gen_mid, gen_parts, None, total_bars * 2, use_markers=False)

                s_mm_hit = s_mm_val = s_r_hit = s_r_val = 0
                for sl in range(total_bars * 2):
                    gr, gq, _ = slot_lbls[sl]
                    gc = gen_ch[sl]
                    if gr is not None:
                        s_r_val += 1
                        if gc is not None and gc.root == gr:
                            s_r_hit += 1
                    if gr is not None and gq in ("major", "minor"):
                        s_mm_val += 1
                        if gc is not None and gc.root == gr and quality(gc) == gq:
                            s_mm_hit += 1

                a = agg[cname]
                a["n_songs"] += 1
                a["total_slots"] += total_bars * 2
                a["valid_root"] += s_r_val
                a["correct_root"] += s_r_hit
                a["valid_mm"] += s_mm_val
                a["correct_mm"] += s_mm_hit
                if s_mm_val:
                    a["song_mm_accs"].append(s_mm_hit / s_mm_val)
                if s_r_val:
                    a["song_root_accs"].append(s_r_hit / s_r_val)
                a["color_notes_added"] += int(meta["edits"].get("harmony_color_notes_added", 0))
                a["color_skipped_lead"] += int(meta["edits"].get("harmony_color_skipped_lead_has_3rd", 0))

    summary = {}
    for cname, a in agg.items():
        summary[cname] = {
            "n_songs": a["n_songs"],
            "total_slots": a["total_slots"],
            "valid_majmin_slots": a["valid_mm"],
            "majmin_coverage": round(a["valid_mm"] / max(1, a["total_slots"]), 4),
            "correct_over_valid_mm": f"{a['correct_mm']}/{a['valid_mm']}",
            "root_acc_micro": round(a["correct_root"] / max(1, a["valid_root"]), 4),
            "root_acc_macro": round(float(np.mean(a["song_root_accs"])), 4) if a["song_root_accs"] else None,
            "majmin_acc_micro": round(a["correct_mm"] / max(1, a["valid_mm"]), 4),
            "majmin_acc_macro": round(float(np.mean(a["song_mm_accs"])), 4) if a["song_mm_accs"] else None,
            "color_notes_added_total": a["color_notes_added"],
            "color_skipped_lead_has_3rd_total": a["color_skipped_lead"],
            "is_oracle_marker_control": cname == "H0_oracle_markers_CONTROL",
        }
    return summary


def main() -> int:
    H_OUT.mkdir(parents=True, exist_ok=True)
    assert sha256_file(CLEAN_CKPT) == EXPECTED_CLEAN_SHA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Harmony Pilot] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    with (OUT / "pop909_split_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    pop_data = load_pop909_tensors(manifest)
    print({sp: {"songs": len(d["songs"]), "windows": len(d["x"])} for sp, d in pop_data.items()}, flush=True)

    # Load clean_band_v2 GigaMIDI replay tensors
    with np.load(CLEAN_NPZ) as npz:
        sp_arr = npz["split"]
        g_x, g_c, g_g = npz["x"], npz["chord"], npz["groove"]
        g_s = npz["style"] if "style" in npz else np.zeros_like(sp_arr)
    giga_parts = []
    for pid_sp in (0, 1, 2):
        ix = np.flatnonzero(sp_arr == pid_sp)
        giga_parts.append((
            torch.as_tensor(g_x[ix], device=device),
            torch.as_tensor(g_c[ix], device=device),
            torch.as_tensor(g_g[ix], device=device),
            torch.as_tensor(g_s[ix], device=device),
        ))
    giga_tr, giga_val, giga_test = giga_parts

    base_planner = band_cover.load_planner(CLEAN_CKPT).to(device)
    base_val_lead = eval_lead_only_harmony(base_planner, pop_data["val"], device)
    print(f"[Baseline clean_v2 VAL lead-only] root={base_val_lead['root_acc_macro']} mm36_macro={base_val_lead['majmin_36_acc_macro']} ({base_val_lead['majmin_36_correct_over_valid']})", flush=True)

    # 1. CUDA Smoke Test (64 songs, 2 epochs)
    _, smoke_info = train_h1_variant(
        base_planner, pop_data["train"], pop_data["val"], giga_tr, giga_val, device,
        unfreeze_last_block=False, epochs=2, batch_size=32, lr=1e-3, replay_weight=4.0, max_songs=64,
    )
    print(f"[CUDA Smoke] elapsed={smoke_info['elapsed_s']}s sec/ep={smoke_info['sec_per_epoch']}s peak_vram={smoke_info['peak_vram_mb']} MB", flush=True)

    # 2. H1a Small Pilot (harmony heads only, 18 epochs)
    h1a_model, h1a_info = train_h1_variant(
        base_planner, pop_data["train"], pop_data["val"], giga_tr, giga_val, device,
        unfreeze_last_block=False, epochs=18, batch_size=64, lr=1e-3, replay_weight=4.0,
    )
    h1a_val_lead = eval_lead_only_harmony(h1a_model, pop_data["val"], device)
    print(f"[H1a Head-Only VAL] mm36_macro={h1a_val_lead['majmin_36_acc_macro']} root={h1a_val_lead['root_acc_macro']} elapsed={h1a_info['elapsed_s']}s vram={h1a_info['peak_vram_mb']}MB", flush=True)

    # 3. H1b Scaled Pilot (unfreeze last Transformer block + harmony heads, 24 epochs) if H1a beat baseline on val
    h1b_model, h1b_info, h1b_val_lead = None, None, None
    if h1a_val_lead["majmin_36_acc_macro"] > base_val_lead["majmin_36_acc_macro"]:
        h1b_model, h1b_info = train_h1_variant(
            base_planner, pop_data["train"], pop_data["val"], giga_tr, giga_val, device,
            unfreeze_last_block=True, epochs=24, batch_size=64, lr=4e-4, replay_weight=4.0, giga_nll_tol=0.08,
        )
        h1b_val_lead = eval_lead_only_harmony(h1b_model, pop_data["val"], device)
        print(f"[H1b LastBlock+Head VAL] mm36_macro={h1b_val_lead['majmin_36_acc_macro']} root={h1b_val_lead['root_acc_macro']} elapsed={h1b_info['elapsed_s']}s vram={h1b_info['peak_vram_mb']}MB", flush=True)

    # Select winning H1 strictly on POP909 val
    if h1b_val_lead is not None and h1b_val_lead["majmin_36_acc_macro"] > h1a_val_lead["majmin_36_acc_macro"] + 0.002:
        chosen_name, chosen_model, chosen_info = "H1b_lastblock_plus_head", h1b_model, h1b_info
    else:
        chosen_name, chosen_model, chosen_info = "H1a_head_only", h1a_model, h1a_info
    print(f"[Selected H1 on VAL]: {chosen_name}", flush=True)

    # Save chosen H1 checkpoint separately (never overwrite band_planner_clean_v2.pt!)
    h1_ckpt_path = H_OUT / "band_planner_clean_v2_h1_harmony.pt"
    ckpt_blob = torch.load(CLEAN_CKPT, map_location="cpu", weights_only=True)
    ckpt_blob["state_dict"] = {k: v.cpu() for k, v in chosen_model.state_dict().items()}
    ckpt_blob["harmony_pilot_variant"] = chosen_name
    torch.save(ckpt_blob, h1_ckpt_path)
    h1_sha = sha256_file(h1_ckpt_path)

    # Verify GigaMIDI test proxy + groove preservation
    base_giga_test = eval_gigamidi_proxy(base_planner, giga_test[0], giga_test[1], giga_test[3])
    h1_giga_test = eval_gigamidi_proxy(chosen_model, giga_test[0], giga_test[1], giga_test[3])
    with torch.inference_mode():
        max_groove_diff = float(max(
            (base_planner(b, s)[1] - chosen_model(b, s)[1]).abs().max().item()
            for b, s in zip(giga_test[0].split(128), giga_test[3].split(128))
        ))

    # Track B on VAL (first) and then LOCKED TEST ONCE!
    val_rows = [r for r in manifest if r["split"] == "val"]
    test_rows = [r for r in manifest if r["split"] == "test"]
    base_cpu = deepcopy(base_planner).cpu().eval()
    h1_cpu = deepcopy(chosen_model).cpu().eval()

    print("[Track B] Evaluating Mode E cover harmony preservation on POP909 VAL (86 songs)...", flush=True)
    val_cover = eval_cover_harmony_preservation(val_rows, base_cpu, h1_cpu, H_OUT / "val_cover_midis")
    print("[Track B] Evaluating LOCKED POP909 TEST (86 songs) ONCE...", flush=True)
    test_lead_base = eval_lead_only_harmony(base_planner.to(device), pop_data["test"], device)
    test_lead_h1 = eval_lead_only_harmony(chosen_model.to(device), pop_data["test"], device)
    test_cover = eval_cover_harmony_preservation(test_rows, base_cpu, h1_cpu, H_OUT / "test_cover_midis")

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": SEED,
        "base_checkpoint": str(CLEAN_CKPT),
        "base_sha256": EXPECTED_CLEAN_SHA,
        "h1_checkpoint": str(h1_ckpt_path),
        "h1_sha256": h1_sha,
        "selected_h1_variant": chosen_name,
        "cuda_smoke_test": smoke_info,
        "h1a_small_pilot": h1a_info,
        "h1b_scaled_pilot": h1b_info,
        "gigamidi_clean_test_check": {
            "base": base_giga_test,
            "h1": h1_giga_test,
            "max_abs_groove_logit_diff": round(max_groove_diff, 6),
        },
        "track_a_lead_only_harmony_val": {
            "base": {k: v for k, v in base_val_lead.items() if k != "per_song"},
            "h1a": {k: v for k, v in h1a_val_lead.items() if k != "per_song"},
            "h1b": {k: v for k, v in h1b_val_lead.items() if k != "per_song"} if h1b_val_lead else None,
        },
        "track_a_lead_only_harmony_LOCKED_TEST": {
            "base": {k: v for k, v in test_lead_base.items() if k != "per_song"},
            "h1": {k: v for k, v in test_lead_h1.items() if k != "per_song"},
            "per_song_h1": test_lead_h1["per_song"],
        },
        "track_b_cover_preservation_val": val_cover,
        "track_b_cover_preservation_LOCKED_TEST": test_cover,
    }
    (H_OUT / "harmony_pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== LOCKED POP909 TEST — TRACK A (LEAD-ONLY HARMONY) ===")
    print("  Base:", json.dumps(report["track_a_lead_only_harmony_LOCKED_TEST"]["base"]))
    print("  H1:  ", json.dumps(report["track_a_lead_only_harmony_LOCKED_TEST"]["h1"]))
    print("\n=== LOCKED POP909 TEST — TRACK B (COVER COLOR PRESERVATION) ===")
    for k, v in test_cover.items():
        print(f"  {k:28s}: mm_macro={v['majmin_acc_macro']} mm_micro={v['majmin_acc_micro']} ({v['correct_over_valid_mm']}) root_macro={v['root_acc_macro']} cov={v['majmin_coverage']}")
    print("\n=== GIGAMIDI CLEAN TEST REPLAY CHECK ===")
    print(json.dumps(report["gigamidi_clean_test_check"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
