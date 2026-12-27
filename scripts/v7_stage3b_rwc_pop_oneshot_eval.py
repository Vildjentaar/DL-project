"""Stage 3B (lead_harmony_v7): ONE-SHOT Independent Test Evaluation on the 61 verified RWC-Pop compositions.

STRICT RULES:
- Candidate (`rank_plus_change_aux`, locked `tau=0.05`, trained ONLY on POP909 pure-V4 3-fold OOF)
  and its hyperparameters were 100% LOCKED strictly on POP909 VAL_DEV before running this script.
- ZERO hyperparameter changes or threshold sweeps on RWC-Pop!
- Evaluated ONCE on the locked 61-song RWC-Pop independent manifest (`rwc_pop_independent_test_cache.pt`,
  12,078 valid maj/min slots, 3,196 completely silent full-bar slots, 0 POP909 overlap).
- 86 POP909 TEST songs remain 100% CLOSED and UNTOUCHED.
- Reports results completely separately from POP909.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from songgen.cover.silent_reranker_v7 import apply_silent_reranker_to_song, load_silent_reranker_checkpoint
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import EXPECTED_V4_SHA, V4_CKPT, raw_logits_and_pchg, sha256_file
from v5_stage3_solution_b_and_multiseed import SEEDS, normalize_logp, paired_song_bootstrap
from v6_stage1_top3_and_sparse_subtypes import compute_slot_activity_subtypes, evaluate_top_k_and_slices
from v7_stage1_v4_oof import V7_OUT
from v7_stage2_train_silent_reranker import CKPT_DIR, build_labeled_spans, evaluate_predictions_v7
from v7_stage3_rwc_pop_audit import CACHE_PT

OUT_JSON = V7_OUT / "stage3b_rwc_pop_oneshot_eval.json"
OUT_CSV = V7_OUT / "rwc_pop_per_song_v4_vs_v7.csv"


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert sha256_file(V4_CKPT) == EXPECTED_V4_SHA

    s2 = json.loads((V7_OUT / "stage2_silent_reranker_report.json").read_text(encoding="utf-8"))
    locked_arm = s2["selected_arm_on_val_dev"]
    locked_tau = float(s2["selected_tau_on_val_dev"])
    other_arm = "rank_only" if locked_arm == "rank_plus_change_aux" else "rank_plus_change_aux"
    other_tau = float(s2["arm_dev_summaries"][other_arm]["locked_shared_tau_on_dev"])

    # Pick representative single seed strictly by lowest VAL_DEV rank NLL (NOT by RWC-Pop!)
    dev_runs_locked = s2["arm_runs_meta"][locked_arm]
    best_dev_seed = min(dev_runs_locked, key=lambda r: r["best_dev_rank_nll"])["seed"]

    rwc_blob = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    rwc_songs = rwc_blob["songs"]
    assert len(rwc_songs) == 61, f"Expected 61 verified RWC-Pop songs, got {len(rwc_songs)}"

    # Run locked V4 on RWC-Pop
    m_v4, b_v4 = load_v4_checkpoint(V4_CKPT)
    m_v4 = m_v4.to(device)
    lgs, pcs = raw_logits_and_pchg(m_v4, rwc_songs, b_v4["feature_mode"], device)
    lps = normalize_logp(lgs)
    lcks = [boundary_guided_rerank(lp, pc, **DIRB_CFG) for lp, pc in zip(lps, pcs)]

    # V4 top-1/2/3 diagnostic on RWC-Pop (all & silent_full_bar)
    v4_topk = evaluate_top_k_and_slices(rwc_songs, lps, pcs)
    spans_per_song, silent_masks = build_labeled_spans(rwc_songs, lps, pcs, lcks)
    v4_base = evaluate_predictions_v7(rwc_songs, lcks, lcks, silent_masks)
    v4_p36 = [chord24_to_36(x) for x in lcks]

    print(
        f"[RWC-Pop 61 songs] V4 Baseline: mm_macro={v4_base['mm_macro']:.4f} mm_micro={v4_base['mm_micro']:.4f} "
        f"root={v4_base['root_macro']:.4f} | top3_all={v4_topk['slices']['all']['top3_micro']:.4f} "
        f"top3_sil={v4_topk['slices']['sparse_empty_full_bar']['top3_micro']:.4f} | "
        f"sil={v4_base['silent_correct']}/{v4_base['silent_slots']} ({v4_base['silent_accuracy']:.4f}) "
        f"[chg={v4_base['silent_change_correct']}/{v4_base['silent_change_slots']}, hold={v4_base['silent_hold_correct']}/{v4_base['silent_hold_slots']}] | "
        f"chgF1={v4_base['exact_chg_f1']:.4f} FA/M={v4_base['false_alarms']}/{v4_base['missed_changes']}",
        flush=True,
    )

    arm_evals = {}
    per_song_rows = []
    for arm_nm, tau in ((locked_arm, locked_tau), (other_arm, other_tau)):
        per_seed = []
        for sd in SEEDS:
            ckpt = CKPT_DIR / f"V7_{arm_nm}_s{sd}.pt"
            m, _ = load_silent_reranker_checkpoint(ckpt)
            m = m.to(device)
            preds = [apply_silent_reranker_to_song(m, sp, lk, sm, device, margin_tau=tau)[0]
                     for sp, lk, sm in zip(spans_per_song, lcks, silent_masks)]
            ev = evaluate_predictions_v7(rwc_songs, preds, lcks, silent_masks)
            # Note: compute sparse_mask on RWC-Pop songs for paired_song_bootstrap helper
            for s in rwc_songs:
                if "sparse_mask" not in s:
                    s["sparse_mask"] = compute_slot_activity_subtypes(s)["sparse"]
            boot = paired_song_bootstrap(rwc_songs, v4_p36, [chord24_to_36(x) for x in preds], n_boot=1000, seed=42)
            per_seed.append({"seed": sd, "margin_tau": tau, "ckpt_sha256": sha256_file(ckpt), "eval": ev, "bootstrap_vs_v4": boot})
            print(
                f"  RWC [{arm_nm:20s} s={sd:3d} tau={tau:.2f}] | "
                f"sil={ev['silent_correct']}/{ev['silent_slots']} ({ev['silent_delta_chords_vs_v4']:+d}, {ev['silent_accuracy']:.4f}) "
                f"[chg={ev['silent_change_correct']}/{ev['silent_change_slots']}, hold={ev['silent_hold_correct']}/{ev['silent_hold_slots']}] | "
                f"mm={ev['mm_macro']:.4f} chgF1={ev['exact_chg_f1']:.4f} FA/M={ev['false_alarms']}/{ev['missed_changes']} | "
                f"int={ev['changed_slots']} (H:{ev['intervened_valid_helped']}/B:{ev['intervened_valid_hurt']}) out={ev['changed_outside_silent_bars']}",
                flush=True,
            )

            if arm_nm == locked_arm and sd == best_dev_seed:
                for s, lk, pr, sm in zip(rwc_songs, lcks, preds, silent_masks):
                    mm = s["majmin"]
                    vm = mm >= 0
                    sv = sm & vm
                    b36, p36 = chord24_to_36(lk), chord24_to_36(pr)
                    v4_sc = int(((b36 == mm) & sv).sum())
                    v7_sc = int(((p36 == mm) & sv).sum())
                    per_song_rows.append({
                        "rm_id": s["piece_id"],
                        "choco_id": s["choco_id"],
                        "title": s["title"],
                        "performer": s["performer"],
                        "valid_slots": int(vm.sum()),
                        "silent_slots": int(sv.sum()),
                        "v4_mm_acc": round(float((b36[vm] == mm[vm]).mean()), 4),
                        "v7_mm_acc": round(float((p36[vm] == mm[vm]).mean()), 4),
                        "v4_silent_correct": v4_sc,
                        "v7_silent_correct": v7_sc,
                        "delta_silent_chords": v7_sc - v4_sc,
                        "changed_slots": int((pr != lk).sum()),
                        "changed_outside_silent": int(((pr != lk) & (~sm)).sum()),
                    })

        keys = ["silent_correct", "silent_delta_chords_vs_v4", "silent_accuracy", "silent_change_accuracy",
                "silent_hold_accuracy", "mm_macro", "mm_micro", "exact_chg_f1", "false_alarms", "missed_changes",
                "changed_slots", "intervened_valid_helped", "intervened_valid_hurt"]
        mean_3s = {k: {"mean": round(float(np.mean([e["eval"][k] for e in per_seed])), 4),
                       "std": round(float(np.std([e["eval"][k] for e in per_seed])), 4)} for k in keys}
        arm_evals[arm_nm] = {"locked_tau": tau, "per_seed": per_seed, "mean_3seed": mean_3s}

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_song_rows[0].keys()))
        w.writeheader()
        w.writerows(per_song_rows)

    out = {
        "stage": "V7_stage3b_rwc_pop_oneshot_independent_eval",
        "pop909_test_untouched": True,
        "n_independent_songs": len(rwc_songs),
        "n_valid_mm_slots": v4_base["silent_slots"] and int(sum((s["majmin"] >= 0).sum() for s in rwc_songs)),
        "n_silent_full_bar_valid_slots": v4_base["silent_slots"],
        "locked_primary_arm": locked_arm,
        "locked_primary_tau": locked_tau,
        "locked_primary_best_dev_seed": best_dev_seed,
        "v4_baseline_rwc_pop": v4_base,
        "v4_topk_rwc_pop": {
            "all": v4_topk["slices"]["all"],
            "dense": v4_topk["slices"]["dense"],
            "sparse": v4_topk["slices"]["sparse"],
            "sparse_empty_full_bar": v4_topk["slices"]["sparse_empty_full_bar"],
        },
        "v7_arms_rwc_pop": arm_evals,
        "per_song_csv": str(OUT_CSV),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[V7 Stage 3B] Saved {OUT_JSON} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
