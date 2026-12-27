"""Locked One-Shot Re-Comparison ("yeniden kıyas" — strictly AFTER candidate & tau were locked on VAL_DEV/VAL_HOLD!)
Evaluates locked `LongGapBridge_real_plus_synth4bar_ext` (3 seeds: 42, 101, 202) vs V4 & V7 on:
  1) Historical POP909 `test` (86 songs — previously opened, reported strictly as 'yeniden kıyas')
  2) Historical RWC-Pop (61 verified songs — previously opened in V7, reported strictly as 'yeniden kıyas')
NEVER used to change any hyperparameter, architecture, or threshold!
Also verifies CLI single-track vs multi-track isolation with the locked LongGapBridge checkpoint.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony_v4 import (
    boundary_guided_rerank,
    extract_lead_v4_full_features,
    load_v4_checkpoint,
    slice_feature_mode,
)
from songgen.cover.long_gap_harmony_v8 import extract_long_gap_top3_spans
from songgen.cover.silent_reranker_v7 import (
    apply_silent_reranker_to_song,
    extract_silent_top3_spans,
    load_silent_reranker_checkpoint,
)
from v2_stage3_long_gap_harmony_gpu import (
    CKPT_DIR,
    OUT,
    V4_CKPT,
    V5_CACHE,
    V7_AUX_CKPT,
    V7_RANK_CKPT,
    classify_silence_slices,
    evaluate_predictions_with_slices,
)

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
PLANNER = ROOT / "outputs/clean_band_v2/run_clean_v2/band_planner_clean_v2.pt"
LEAD_SYNTH = ROOT / "outputs/arrangement_nightly_v1/stage3a_harmony/synthetic_v4_v7_check/synth_16bar_lead_only.mid"


@torch.inference_mode()
def run_v4_on_items(items: list[dict], v4_m, v4_b, device: torch.device):
    rcfg = v4_b.get("rerank_cfg")
    fmode = v4_b["feature_mode"]
    logps, pchgs, locks = [], [], []
    for it in items:
        xf = slice_feature_mode(it["feats_v4"], fmode)
        out = v4_m(torch.from_numpy(xf).unsqueeze(0).to(device))
        lp = F.log_softmax(out["chord24_logits"][0], dim=-1).cpu().numpy()
        pc = torch.sigmoid(out["change_logits"][0]).cpu().numpy()
        lk = boundary_guided_rerank(lp, pc, **rcfg) if rcfg else lp.argmax(axis=-1)
        logps.append(lp)
        pchgs.append(pc)
        locks.append(lk)
    return logps, pchgs, locks


def eval_split_recomparison(split_label: str, items: list[dict], v4_m, v4_b, device: torch.device) -> dict:
    logps, pchgs, locks = run_v4_on_items(items, v4_m, v4_b, device)
    slices = [classify_silence_slices(it["lead"], int(it["bars"])) for it in items]
    v7_spans = [extract_silent_top3_spans(lp, lk, pc, sl["active_steps"], sl["full_silent_bar"])
                for lp, pc, lk, sl in zip(logps, pchgs, locks, slices)]
    v8_spans = [extract_long_gap_top3_spans(lp, lk, pc, sl["active_steps"], sl["full_silent_bar"], it["lead"])
                for it, lp, pc, lk, sl in zip(items, logps, pchgs, locks, slices)]

    res = {"split_label": split_label, "status": "yeniden_kiyas_previously_opened_set_locked_candidate_only"}
    res["V4_control"] = evaluate_predictions_with_slices(items, logps, locks, slices, locks)

    for lbl, ck in [("V7_aux_s42", V7_AUX_CKPT), ("V7_rank_s42", V7_RANK_CKPT)]:
        m, b = load_silent_reranker_checkpoint(ck)
        m = m.to(device).eval()
        tau = float(b.get("margin_tau", 0.05))
        preds = [apply_silent_reranker_to_song(m, sp, lk, sl["full_silent_bar"], device, margin_tau=tau)[0]
                 for sp, lk, sl in zip(v7_spans, locks, slices)]
        res[lbl] = evaluate_predictions_with_slices(items, logps, preds, slices, locks)

    v8_seeds = {}
    for s in (42, 101, 202):
        ck = CKPT_DIR / f"LongGapBridge_real_plus_synth4bar_ext_s{s}.pt"
        m, b = load_silent_reranker_checkpoint(ck)
        m = m.to(device).eval()
        tau = float(b.get("margin_tau", 0.05))
        preds = [apply_silent_reranker_to_song(m, sp, lk, sl["full_silent_bar"], device, margin_tau=tau)[0]
                 for sp, lk, sl in zip(v8_spans, locks, slices)]
        v8_seeds[f"s{s}"] = evaluate_predictions_with_slices(items, logps, preds, slices, locks)

    res["LongGapBridge_3seed_runs"] = v8_seeds
    res["LongGapBridge_3seed_mean_std"] = {
        "mm_macro": [round(float(np.mean([v8_seeds[f"s{s}"]["mm_macro"] for s in (42, 101, 202)])), 4),
                     round(float(np.std([v8_seeds[f"s{s}"]["mm_macro"] for s in (42, 101, 202)])), 4)],
        "exact_chgF1": [round(float(np.mean([v8_seeds[f"s{s}"]["exact_chgF1"] for s in (42, 101, 202)])), 4),
                        round(float(np.std([v8_seeds[f"s{s}"]["exact_chgF1"] for s in (42, 101, 202)])), 4)],
        "full_sil_correct": [round(float(np.mean([v8_seeds[f"s{s}"]["slices"]["full_silent_bar"]["correct_slots"] for s in (42, 101, 202)])), 1),
                             round(float(np.std([v8_seeds[f"s{s}"]["slices"]["full_silent_bar"]["correct_slots"] for s in (42, 101, 202)])), 1)],
        "long_4plus_correct": [round(float(np.mean([v8_seeds[f"s{s}"]["slices"]["long_4plus_bar_gap"]["correct_slots"] for s in (42, 101, 202)])), 1),
                               round(float(np.std([v8_seeds[f"s{s}"]["slices"]["long_4plus_bar_gap"]["correct_slots"] for s in (42, 101, 202)])), 1)],
        "all_3_seeds_beat_V4_chgF1": all(v8_seeds[f"s{s}"]["exact_chgF1"] >= res["V4_control"]["exact_chgF1"] for s in (42, 101, 202)),
        "all_3_seeds_zero_outside": all(v8_seeds[f"s{s}"]["changed_outside_silent_bars"] == 0 for s in (42, 101, 202)),
    }
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v4_m, v4_b = load_v4_checkpoint(V4_CKPT)
    v4_m = v4_m.to(device).eval()

    # 1. Historical POP909 test (86 songs) locked re-comparison
    cache = torch.load(V5_CACHE, map_location="cpu", weights_only=False)
    pop_test = eval_split_recomparison("POP909_old_test_86_recomparison", cache["test"], v4_m, v4_b, device)
    print("[Locked Recomp POP909 old test 86]:")
    print(f"  V4      : mm={pop_test['V4_control']['mm_macro']} chg={pop_test['V4_control']['exact_chgF1']} sil={pop_test['V4_control']['slices']['full_silent_bar']['correct_slots']} 4+={pop_test['V4_control']['slices']['long_4plus_bar_gap']['correct_slots']}")
    print(f"  V7_aux  : mm={pop_test['V7_aux_s42']['mm_macro']} chg={pop_test['V7_aux_s42']['exact_chgF1']} sil={pop_test['V7_aux_s42']['slices']['full_silent_bar']['correct_slots']} 4+={pop_test['V7_aux_s42']['slices']['long_4plus_bar_gap']['correct_slots']}")
    print(f"  V8_3seed: {pop_test['LongGapBridge_3seed_mean_std']}")

    # 2. Historical RWC-Pop (61 verified songs) locked re-comparison if local cache exists
    rwc_res = None
    rwc_cache = ROOT / "outputs/arrangement_lead_harmony_v7/rwc_pop_independent_test_cache.pt"
    if rwc_cache.is_file():
        rwc_blob = torch.load(rwc_cache, map_location="cpu", weights_only=False)
        rwc_items = rwc_blob["songs"]
        for it in rwc_items:
            if "feats_v4" not in it:
                it["feats_v4"] = extract_lead_v4_full_features(it["lead"], int(it["bars"]))
        rwc_res = eval_split_recomparison("RWC_Pop_61_recomparison", rwc_items, v4_m, v4_b, device)
        print("[Locked Recomp RWC-Pop 61]:")
        print(f"  V4      : mm={rwc_res['V4_control']['mm_macro']} chg={rwc_res['V4_control']['exact_chgF1']} sil={rwc_res['V4_control']['slices']['full_silent_bar']['correct_slots']} 4+={rwc_res['V4_control']['slices']['long_4plus_bar_gap']['correct_slots']}")
        print(f"  V7_aux  : mm={rwc_res['V7_aux_s42']['mm_macro']} chg={rwc_res['V7_aux_s42']['exact_chgF1']} sil={rwc_res['V7_aux_s42']['slices']['full_silent_bar']['correct_slots']} 4+={rwc_res['V7_aux_s42']['slices']['long_4plus_bar_gap']['correct_slots']}")
        print(f"  V8_3seed: {rwc_res['LongGapBridge_3seed_mean_std']}")
    else:
        rwc_res = {"skipped_reason": f"cache not found: {rwc_cache}"}

    # 3. CLI Isolation Check with LongGapBridge checkpoint
    ck_v8 = CKPT_DIR / "LongGapBridge_real_plus_synth4bar_ext_s42.pt"
    out_lo = OUT / "cli_check_v8_lead_only"
    r_ok = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(LEAD_SYNTH), str(PLANNER), "-", str(out_lo),
        "--style", "metal", "--arrangement-mode", "E", "--full-song",
        "--harmony-color-mode", "color_layer_v1",
        "--lead-harmony-checkpoint", str(V4_CKPT),
        "--silent-reranker-checkpoint", str(ck_v8),
        "--midi-only",
    ], capture_output=True, text=True)
    assert r_ok.returncode == 0, r_ok.stderr
    rep_lo = json.loads((out_lo / "cover.json").read_text(encoding="utf-8"))

    r_bad = subprocess.run([
        sys.executable, "-m", "songgen.cover.cover_song",
        str(LEAD_SYNTH), str(PLANNER), "-", str(OUT / "cli_check_v8_multitrack_reject"),
        "--style", "metal", "--arrangement-mode", "E",
        "--silent-reranker-checkpoint", str(ck_v8),
        "--midi-only",
    ], capture_output=True, text=True)
    assert r_bad.returncode != 0

    cli_check = {
        "lead_only_cli_ok": True,
        "v8_changed_outside_silent_bars": rep_lo["silent_reranker_v7"]["changed_outside_silent_bars"],
        "v8_intervened_slots": rep_lo["silent_reranker_v7"]["n_intervened"],
        "v8_hash_logged": rep_lo["weights_loaded"]["silent_reranker"]["sha256"],
        "multitrack_rejected_v8_without_lead_harmony": r_bad.returncode != 0,
    }
    print("[CLI Check V8]:", json.dumps(cli_check, indent=2))

    out_obj = {"pop909_old_test_86_recomparison": pop_test, "rwc_pop_61_recomparison": rwc_res, "cli_isolation_v8": cli_check}
    (OUT / "stage3b_locked_recomparison_report.json").write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3B] Saved to {OUT / 'stage3b_locked_recomparison_report.json'}")


if __name__ == "__main__":
    main()
