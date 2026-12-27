"""v2 Stage 3: Audit local tab/MIDI data and train a small symbolic RiffCellSelector on the leakage-audited
clean_band_v2 rock/metal dataset (song-level split, 0 overlap with v2 eval / 70 screened / 3 calibration / motif_dev).

Note: This is symbolic guitar accompaniment / riff-cell & ending-variation selection learning (not cover-pair training).
No human-labeled section transition dataset exists locally, so the 75% human-labeled transition target stays OPEN.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from songgen.cover.cohesive_v2 import (
    CELL_PROFILES,
    ENDING_VARIATIONS,
    RIFF_CELLS,
    RiffCellSelector,
    selector_feature_vector,
)

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
CLEAN_DS = H / "outputs/clean_band_v2/dataset"
OUT = H / "outputs/arrangement_musicality_v2/stage3_training"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_data_audit() -> dict:
    dadagp_gps = list((P / "dadaGP-main").rglob("*.gp*")) if (P / "dadaGP-main").exists() else []
    gaps_mids = list((P / "GAPS-dataset").rglob("*.mid")) if (P / "GAPS-dataset").exists() else []
    clean_audit = json.loads((CLEAN_DS / "clean_dataset_audit.json").read_text(encoding="utf-8"))
    return {
        "dadaGP_local": {
            "present": (P / "dadaGP-main").exists(),
            "gp_files_found": [str(f.name) for f in dadagp_gps],
            "usable_for_training": False,
            "reason": "Only repo code + 2 example .gp3 files and blank.gp5; full DadaGP corpus not downloaded locally.",
        },
        "progGP_local": {
            "present": False,
            "usable_for_training": False,
            "reason": "Not present anywhere in local workspace.",
        },
        "GAPS_dataset_local": {
            "present": (P / "GAPS-dataset").exists(),
            "midi_files_found": len(gaps_mids),
            "usable_for_rock_metal_band_training": False,
            "reason": "401 solo classical/acoustic guitar pieces; no rock/metal band roles, no cover pairs, no section transition labels.",
        },
        "guitar_techs_local": {
            "present": (P / "DL-project-main/DL-project-main/outputs/guitar_techs").exists(),
            "contents": ["P1_techniques.zip (single-technique exercises)", "P3_music.zip", "paired_tabs_audit.json (historical summary only; 1,387 .gp5 source files not present locally)"],
            "usable_for_section_transition_training": False,
        },
        "clean_band_v2_dataset_used": {
            "path": str(CLEAN_DS / "band_data.npz"),
            "band_data_sha256": sha256_file(CLEAN_DS / "band_data.npz"),
            "manifest_csv": str(CLEAN_DS / "clean_songs_manifest.csv"),
            "dataset_version": clean_audit.get("dataset_version", "clean-band-v2-from-labeled-v3"),
            "songs_included": clean_audit.get("clean_files_retained", 1933),
            "split_unit": "song_and_composition_group_zero_overlap",
            "overlap_with_reserved_134_v2_70_screened_3_calib_motif_dev": 0,
            "labels_available_in_band_data": ["lead_melody_features (x)", "half_bar_harmony (chord)", "bass/guitar/kick/snare/hat_8step_onsets (groove)", "style (rock/metal)"],
            "labels_not_available": ["human_section_transition_labels", "tab_fretting/articulation_labels", "cover_pair_alignment"],
            "learning_framing": "symbolic_guitar_accompaniment_riff_cell_and_ending_selector_NOT_cover_pairs",
        },
        "human_labeled_75pct_transition_target": {
            "status": "OPEN_NO_PERMITTED_HUMAN_TRANSITION_LABELS_LOCALLY",
            "note": "No permitted human-labeled section transition dev set exists locally; 75% target is NOT claimed. Automatic/synthetic checks are reported separately.",
        },
    }


def extract_examples_from_band_data(npz_path: Path):
    """Extract 2-bar (feature, cell_label, ending_label, split_id) examples from clean_band_v2/band_data.npz."""
    d = np.load(npz_path, allow_pickle=True)
    X_mel = d["x"]          # (N, 16, 20): half-bar melody features
    chords = d["chord"]     # (N, 16): chord id 0..35
    groove = d["groove"]    # (N, 16, 5, 8): [bass, guitar, kick, snare, hat] x 8 sixteenths per half-bar
    splits = d["split"]     # (N,): 0=train, 1=val, 2=test
    styles = d["style"]     # (N,): 0=rock, 1=metal, 2=unknown

    feats, y_cell, y_end, y_split = [], [], [], []
    cell_norms = np.linalg.norm(CELL_PROFILES, axis=1) + 1e-6

    for w in range(len(splits)):
        if styles[w] not in (0, 1):
            continue
        # Total accompaniment activity per bar (8 bars = 16 slots)
        bar_act = groove[w].reshape(8, 2, 5, 8).sum(axis=(1, 2, 3))
        w_max = float(bar_act.max())
        if w_max < 4.0:
            continue
        bar_lvl = np.clip(bar_act / max(w_max, 18.0), 0.0, 1.0)
        is_metal = 1.0 if styles[w] == 1 else 0.0

        prev_cid = -1
        for pair in range(4):  # 4 consecutive 2-bar phrases inside each 8-bar window
            b0, b1 = 2 * pair, 2 * pair + 1
            s0, s1, s2, s3 = 4 * pair, 4 * pair + 1, 4 * pair + 2, 4 * pair + 3
            # Extract 16-dim 8th-note guitar onset profile for this 2-bar pair
            g_slots = groove[w, s0 : s3 + 1, 1, :]  # (4, 8)
            g_8th = np.maximum(g_slots[:, 0::2], g_slots[:, 1::2]).reshape(16)  # (16,)
            if g_8th.sum() < 1.5:
                prev_cid = -1
                continue

            # Nearest musical riff cell label (0..5) by cosine + density match
            g_norm = float(np.linalg.norm(g_8th)) + 1e-6
            cos = (CELL_PROFILES @ g_8th) / (cell_norms * g_norm)
            dens_pen = np.abs(CELL_PROFILES.sum(axis=1) - g_8th.sum()) / 16.0
            cid = int(np.argmax(cos - 0.25 * dens_pen))

            # Ending variation label from Bar 2's second half (slot s3, steps 8..15)
            tail = g_slots[3]  # 8 sixteenth steps of Beat 3-4 of Bar 2
            beat3 = float(tail[:4].sum())
            beat4 = float(tail[4:].sum())
            if beat4 < 0.5 and beat3 >= 0.5:
                eid = 1 if tail[0] >= 0.5 and tail[2] < 0.5 else 0  # rest_breath vs hold_sustain
            elif tail[6] >= 0.5 or tail[7] >= 0.5:
                eid = 2  # pickup_push
            elif beat4 >= 1.5:
                eid = 3  # chord_answer
            else:
                eid = 0  # hold_sustain

            # Context features
            e_lvl = float(0.5 * (bar_lvl[b0] + bar_lvl[b1]))
            prev_lvl = float(bar_lvl[b0 - 1]) if b0 > 0 else e_lvl
            e_delta = e_lvl - prev_lvl
            # Lead presence from melody feature norm
            mel_norms = np.linalg.norm(X_mel[w, s0 : s3 + 1], axis=1)
            lead_dens = float(np.clip(mel_norms.mean() / 2.5, 0.0, 1.0))
            lead_tail_gap = 1.0 if mel_norms[3] < 0.15 else 0.0
            ch_ch = float(sum(chords[w, k] != chords[w, k - 1] for k in (s1, s2, s3)) / 3.0)
            ch_rep = 1.0 if (pair >= 2 and np.array_equal(chords[w, s0 : s3 + 1], chords[w, s0 - 4 : s0])) else 0.0
            tier_idx = 0 if e_lvl < 0.34 else (2 if e_lvl > 0.64 else 1)

            feat = selector_feature_vector(
                energy_level=e_lvl,
                energy_delta=e_delta,
                lead_density_bar=lead_dens,
                lead_tail_gap=lead_tail_gap,
                harmony_changes_bar=ch_ch,
                harmony_repeats=ch_rep,
                is_metal=is_metal,
                tier_idx=tier_idx,
                prev_cell_id=prev_cid,
            )
            feats.append(feat)
            y_cell.append(cid)
            y_end.append(eid)
            y_split.append(int(splits[w]))
            prev_cid = cid

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(y_cell, dtype=np.int64),
        np.asarray(y_end, dtype=np.int64),
        np.asarray(y_split, dtype=np.int64),
    )


def eval_model(model: RiffCellSelector, X: np.ndarray, yc: np.ndarray, ye: np.ndarray, device: torch.device) -> dict:
    model.eval()
    with torch.inference_mode():
        tx = torch.from_numpy(X).to(device)
        lc, le = model(tx)
        pc = lc.argmax(dim=-1).cpu().numpy()
        pe = le.argmax(dim=-1).cpu().numpy()
        ce_c = float(nn.functional.cross_entropy(lc.cpu(), torch.from_numpy(yc)).item())
        ce_e = float(nn.functional.cross_entropy(le.cpu(), torch.from_numpy(ye)).item())
    # Macro-F1 / balanced accuracy on 6 riff cells
    recalls = []
    for k in range(len(RIFF_CELLS)):
        m = yc == k
        if m.any():
            recalls.append(float((pc[m] == k).mean()))
    return {
        "cell_acc": round(float((pc == yc).mean()), 4),
        "cell_macro_recall": round(float(np.mean(recalls)), 4),
        "cell_nll": round(ce_c, 4),
        "ending_acc": round(float((pe == ye).mean()), 4),
        "ending_nll": round(ce_e, 4),
    }


def train_one(Xtr, yctr, yetr, Xva, ycva, yeva, *, hidden: int, lr: float, wd: float, epochs: int, seed: int, label_smoothing: float = 0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiffCellSelector(in_dim=Xtr.shape[1], hidden=hidden).to(device)

    # Mild inverse-sqrt class weighting so rare riff cells aren't collapsed to majority
    cnt_c = np.bincount(yctr, minlength=len(RIFF_CELLS)).astype(np.float32)
    w_c = torch.from_numpy((cnt_c.sum() / np.maximum(cnt_c, 1.0)) ** 0.35).to(device)
    w_c = w_c / w_c.mean()
    cnt_e = np.bincount(yetr, minlength=len(ENDING_VARIATIONS)).astype(np.float32)
    w_e = torch.from_numpy((cnt_e.sum() / np.maximum(cnt_e, 1.0)) ** 0.35).to(device)
    w_e = w_e / w_e.mean()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_c_fn = nn.CrossEntropyLoss(weight=w_c, label_smoothing=label_smoothing)
    loss_e_fn = nn.CrossEntropyLoss(weight=w_e, label_smoothing=label_smoothing)

    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(yctr), torch.from_numpy(yetr))
    dl = DataLoader(ds, batch_size=256, shuffle=True)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    best_val = None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for bx, byc, bye in dl:
            bx, byc, bye = bx.to(device), byc.to(device), bye.to(device)
            opt.zero_grad()
            lc, le = model(bx)
            loss = loss_c_fn(lc, byc) + 0.6 * loss_e_fn(le, bye)
            loss.backward()
            opt.step()
        val_m = eval_model(model, Xva, ycva, yeva, device)
        score = 0.5 * val_m["cell_acc"] + 0.5 * val_m["cell_macro_recall"] + 0.25 * val_m["ending_acc"]
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    dt = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model.cpu(), {
        "hidden": hidden,
        "lr": lr,
        "weight_decay": wd,
        "label_smoothing": label_smoothing,
        "epochs": epochs,
        "seed": seed,
        "best_epoch": best_epoch,
        "elapsed_s": round(dt, 2),
        "val_metrics": best_val,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = build_data_audit()
    (OUT / "stage3_data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("[Stage3] Data audit written.")

    X, yc, ye, sp = extract_examples_from_band_data(CLEAN_DS / "band_data.npz")
    tr, va, te = sp == 0, sp == 1, sp == 2
    print(f"[Stage3] Extracted 2-bar examples: train={tr.sum()} val={va.sum()} internal_test={te.sum()}")
    print("  train cell dist:", dict(sorted(Counter(yc[tr].tolist()).items())))
    print("  train end  dist:", dict(sorted(Counter(ye[tr].tolist()).items())))

    # Majority & energy-tier rule baselines on val
    maj_c = int(Counter(yc[tr].tolist()).most_common(1)[0][0])
    maj_e = int(Counter(ye[tr].tolist()).most_common(1)[0][0])
    rule_c_va = np.where(X[va, 7] > 0.5, 0, np.where(X[va, 9] > 0.5, 4, 2))
    baselines = {
        "majority_val_cell_acc": round(float((yc[va] == maj_c).mean()), 4),
        "majority_val_ending_acc": round(float((ye[va] == maj_e).mean()), 4),
        "tier_rule_val_cell_acc": round(float((yc[va] == rule_c_va).mean()), 4),
    }
    print("  Baselines on val:", baselines)

    # 1. Smoke train (3 epochs)
    _, smoke_info = train_one(X[tr], yc[tr], ye[tr], X[va], yc[va], ye[va], hidden=32, lr=3e-3, wd=1e-4, epochs=3, seed=42)
    print("  Smoke train (3 ep):", smoke_info["val_metrics"])

    # 2. Focused Setting A (base) & Setting B (regularized, wider)
    model_a, info_a = train_one(X[tr], yc[tr], ye[tr], X[va], yc[va], ye[va], hidden=48, lr=3e-3, wd=1e-4, epochs=25, seed=42)
    model_b, info_b = train_one(X[tr], yc[tr], ye[tr], X[va], yc[va], ye[va], hidden=64, lr=2e-3, wd=1e-3, epochs=25, seed=42, label_smoothing=0.05)

    device = torch.device("cpu")
    info_a["internal_test_metrics"] = eval_model(model_a, X[te], yc[te], ye[te], device)
    info_b["internal_test_metrics"] = eval_model(model_b, X[te], yc[te], ye[te], device)
    print("  Run A (base):", info_a["val_metrics"], "test:", info_a["internal_test_metrics"])
    print("  Run B (reg) :", info_b["val_metrics"], "test:", info_b["internal_test_metrics"])

    # Pick better on val cell_acc + macro_recall
    score_a = info_a["val_metrics"]["cell_acc"] + info_a["val_metrics"]["cell_macro_recall"]
    score_b = info_b["val_metrics"]["cell_acc"] + info_b["val_metrics"]["cell_macro_recall"]
    chosen_name, chosen_model, chosen_info = ("run_a_base", model_a, info_a) if score_a >= score_b else ("run_b_reg", model_b, info_b)

    ckpt_path = OUT / "riff_cell_selector.pt"
    torch.save({
        "in_dim": int(X.shape[1]),
        "hidden": int(chosen_info["hidden"]),
        "state_dict": chosen_model.state_dict(),
        "cells": list(RIFF_CELLS.keys()),
        "endings": list(ENDING_VARIATIONS),
        "dataset_version": "clean-band-v2-from-labeled-v3",
        "seed": chosen_info["seed"],
        "selected_run": chosen_name,
    }, ckpt_path)
    ckpt_sha = sha256_file(ckpt_path)

    report = {
        "data_audit": audit,
        "example_counts": {"train": int(tr.sum()), "val": int(va.sum()), "internal_test": int(te.sum())},
        "train_cell_distribution": dict(sorted(Counter(yc[tr].tolist()).items())),
        "train_ending_distribution": dict(sorted(Counter(ye[tr].tolist()).items())),
        "val_baselines": baselines,
        "smoke_train": smoke_info,
        "run_a_base": info_a,
        "run_b_reg": info_b,
        "selected_checkpoint": {
            "run": chosen_name,
            "path": str(ckpt_path),
            "sha256": ckpt_sha,
            "param_count": sum(p.numel() for p in chosen_model.parameters()),
        },
    }
    (OUT / "stage3_training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage3] Saved {ckpt_path} (SHA-256: {ckpt_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
