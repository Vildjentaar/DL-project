"""Evaluate fair hierarchical strong-beat baseline and source-velocity ablation for Stage 3 role_velocity_v2.pt.
Does NOT retrain or alter role_velocity_v2.pt (preserves SHA-256 2504d4e0...).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from run_integration_eval_v1 import CLEAN_CKPT, H
from songgen.cover import band_cover
from songgen.cover.velocity_accent import SUPPORTED_ROLES, load_velocity_models
from train_accent_pilot_v2 import (
    A_OUT,
    OUT,
    eval_velocity_predictions,
    extract_role_training_sequences,
    predict_vels_with_model,
)


def fair_hierarchical_strong_beat_vels(seq_list: list[dict], role: str) -> list[np.ndarray]:
    """Non-degenerate hierarchical metric accent rule: downbeat > half-bar > backbeat > 8ths > 16ths."""
    out = []
    for item in seq_list:
        vs = []
        for st in item["steps"]:
            pos = st % 16
            if role == "drums":
                # Kick on 0 / snare backbeats on 4,12 get highest, beat 8 mid-high, offbeats low
                if pos == 0:
                    v = 114.0
                elif pos in (4, 12):
                    v = 108.0
                elif pos == 8:
                    v = 96.0
                elif pos % 2 == 0:
                    v = 82.0
                else:
                    v = 68.0
            else:
                # Guitar / bass: beat 1 strongest, beat 3 secondary, beats 2/4 medium, offbeats lower
                if pos == 0:
                    v = 110.0
                elif pos == 8:
                    v = 100.0
                elif pos in (4, 12):
                    v = 88.0
                elif pos % 2 == 0:
                    v = 78.0
                else:
                    v = 68.0
            vs.append(v)
        out.append(np.array(vs, dtype=np.float32))
    return out


def predict_no_src_vel(model, seq_list: list[dict], threshold: float, device: torch.device) -> list[np.ndarray]:
    masked = []
    for item in seq_list:
        it = dict(item)
        xm = item["x"].copy()
        xm[:, 8:11] = 0.0
        it["x"] = xm
        masked.append(it)
    return predict_vels_with_model(model, masked, threshold, device)


def main() -> int:
    rep_path = A_OUT / "accent_pilot_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    ckpt = Path(rep["checkpoint"])
    models, _ = load_velocity_models(ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in models.values():
        m.to(device).eval()

    with (OUT / "accent_role_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    planner = band_cover.load_planner(CLEAN_CKPT)
    data = extract_role_training_sequences(manifest, planner, max_train=1, max_eval=80, bars_cap=16)
    seqs = data["seqs"]

    for role in SUPPORTED_ROLES:
        thr = float(rep["thresholds"][role])
        for sp in ("val", "test"):
            s = seqs[sp][role]
            fair_m = eval_velocity_predictions(s, role, fair_hierarchical_strong_beat_vels(s, role))
            no_src = eval_velocity_predictions(s, role, predict_no_src_vel(models[role], s, thr, device))
            rep["role_reports"][role][sp]["fair_hierarchical_metric_rule"] = fair_m
            rep["role_reports"][role][sp]["learned_no_src_vel_ablation"] = no_src
            print(
                f"[{role:6s} {sp:4s}] ModeE={rep['role_reports'][role][sp]['mode_e_legacy']['macro_accent_f1']:.4f} | "
                f"FairMetricRule={fair_m['macro_accent_f1']:.4f} | "
                f"Learned(noSrcVel)={no_src['macro_accent_f1']:.4f} | "
                f"Learned(full)={rep['role_reports'][role][sp]['learned_role_vel']['macro_accent_f1']:.4f}"
            )

    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("Updated", rep_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
