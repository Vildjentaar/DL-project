"""Evaluate LeadHarmonyV8CRF + LongGapPhraseBridgeNet synergy on VAL_DEV / VAL_HOLD / VAL_ALL,
plus locked one-shot 'yeniden kıyas' on historical POP909 old test (86) and RWC-Pop (61).

STRICT PROTOCOL:
- Candidate `V8_CRF_OOF_KD` and representative seed `s202` were ALREADY selected strictly on VAL_DEV.
- ZERO hyperparameter or threshold tuning on VAL_HOLD, POP909 test, or RWC-Pop!
- Also evaluates `V8_CRF` + locked `LongGapBridge_real_plus_synth4bar_ext_s42.pt` (trained on V4 OOF,
  zero retraining) to test whether cross-model silent-bar bridging rescues silent bars while keeping
  V8 CRF's +4 point chord-change F1 and +2.2 point dense-slot accuracy gains!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, extract_lead_v4_full_features, load_v4_checkpoint, slice_feature_mode
from songgen.cover.lead_harmony_v5 import extract_lead_v5_full_features
from songgen.cover.lead_harmony_v8_crf import load_v8_crf_checkpoint
from songgen.cover.long_gap_harmony_v8 import extract_long_gap_top3_spans
from songgen.cover.silent_reranker_v7 import apply_silent_reranker_to_song, load_silent_reranker_checkpoint
from train_lead_harmony_v8_crf import CKPT_DIR, OUT_DIR, eval_v8_preds, infer_v8
from v2_stage3_long_gap_harmony_gpu import classify_silence_slices, evaluate_predictions_with_slices
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import OUT as V5_OUT, V4_CKPT, raw_logits_and_pchg
from v5_stage2_solution_a_ablations import V5_CACHE_PT
from v5_stage3_solution_b_and_multiseed import SEEDS, normalize_logp, paired_song_bootstrap

ROOT = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project\DL-project-handoff")
V8_BRIDGE_CKPT = ROOT / "outputs/arrangement_nightly_v2/stage3_long_gap_harmony/checkpoints/LongGapBridge_real_plus_synth4bar_ext_s42.pt"
RWC_CACHE = ROOT / "outputs/arrangement_lead_harmony_v7/rwc_pop_independent_test_cache.pt"


def eval_split_full(
    split_label: str,
    songs: list[dict],
    v4_m,
    v4_b,
    v8_models: dict[int, torch.nn.Module],
    bridge_m,
    bridge_tau: float,
    device: torch.device,
) -> dict:
    # Ensure feats_v5 & sparse_mask exist (e.g., for RWC-Pop 61!)
    for s in songs:
        if "feats_v4" not in s:
            s["feats_v4"] = extract_lead_v4_full_features(s["lead"], int(s["bars"]))
        if "feats_v5" not in s:
            s["feats_v5"] = extract_lead_v5_full_features(s["lead"], int(s["bars"]))
        if "sparse_mask" not in s:
            sl = classify_silence_slices(s["lead"], int(s["bars"]))
            s["sparse_mask"] = sl["active_steps"] <= 2

    slices = [classify_silence_slices(s["lead"], int(s["bars"])) for s in songs]

    # V4 control
    lgs_v4, pcs_v4 = raw_logits_and_pchg(v4_m, songs, v4_b["feature_mode"], device)
    lps_v4 = normalize_logp(lgs_v4)
    lcks_v4 = [boundary_guided_rerank(lp, pc, **DIRB_CFG) for lp, pc in zip(lps_v4, pcs_v4)]
    v4_ev = eval_v8_preds(songs, lcks_v4, lps_v4, pcs_v4)
    v4_sl = evaluate_predictions_with_slices(songs, lps_v4, lcks_v4, slices, lcks_v4)
    v4_p36 = [chord24_to_36(p) for p in lcks_v4]

    # V4 + LongGapBridge
    b_spans_v4 = [
        extract_long_gap_top3_spans(lp, lk, pc, sl["active_steps"], sl["full_silent_bar"], s["lead"])
        for s, lp, pc, lk, sl in zip(songs, lps_v4, pcs_v4, lcks_v4, slices)
    ]
    v4_br_preds = [
        apply_silent_reranker_to_song(bridge_m, sp, lk, sl["full_silent_bar"], device, margin_tau=bridge_tau)[0]
        for sp, lk, sl in zip(b_spans_v4, lcks_v4, slices)
    ]
    v4_br_ev = eval_v8_preds(songs, v4_br_preds, lps_v4, pcs_v4)
    v4_br_sl = evaluate_predictions_with_slices(songs, lps_v4, v4_br_preds, slices, lcks_v4)

    # V8_CRF per seed + marginal argmax + V8_CRF + LongGapBridge
    seed_res = {}
    all_mls, all_pcs, all_vits = {}, {}, {}
    for sd in SEEDS:
        vp, ml, pc = infer_v8(v8_models[sd], songs, device)
        all_vits[sd], all_mls[sd], all_pcs[sd] = vp, ml, pc
        ev_vit = eval_v8_preds(songs, vp, ml, pc)
        sl_vit = evaluate_predictions_with_slices(songs, ml, vp, slices, vp)

        # Synergy: apply locked LongGapBridge on full_silent_bar using V8 CRF marginals + Viterbi lock!
        b_spans = [
            extract_long_gap_top3_spans(lp, lk, p_c, sl["active_steps"], sl["full_silent_bar"], s["lead"])
            for s, lp, p_c, lk, sl in zip(songs, ml, pc, vp, slices)
        ]
        vp_br = [
            apply_silent_reranker_to_song(bridge_m, sp, lk, sl["full_silent_bar"], device, margin_tau=bridge_tau)[0]
            for sp, lk, sl in zip(b_spans, vp, slices)
        ]
        ev_br = eval_v8_preds(songs, vp_br, ml, pc)
        sl_br = evaluate_predictions_with_slices(songs, ml, vp_br, slices, vp)
        boot_br = paired_song_bootstrap(songs, v4_p36, [chord24_to_36(p) for p in vp_br], n_boot=1000, seed=42)

        seed_res[f"s{sd}"] = {
            "v8_viterbi": ev_vit,
            "v8_viterbi_slices": sl_vit["slices"],
            "v8_viterbi_hold_collapse": sl_vit["long_4plus_hold_collapse"],
            "v8_plus_bridge": ev_br,
            "v8_plus_bridge_slices": sl_br["slices"],
            "v8_plus_bridge_hold_collapse": sl_br["long_4plus_hold_collapse"],
            "v8_plus_bridge_outside_changes": sl_br["changed_outside_silent_bars"],
            "v8_plus_bridge_boot_vs_v4": boot_br,
        }

    # 3-seed marginal ensemble + bridge
    ens_lps = [np.log(np.mean([np.exp(all_mls[s][i]) for s in SEEDS], axis=0).clip(1e-12)) for i in range(len(songs))]
    ens_pcs = [np.mean([all_pcs[s][i] for s in SEEDS], axis=0) for i in range(len(songs))]
    ens_paths = [lp.argmax(axis=-1) for lp in ens_lps]
    b_spans_ens = [
        extract_long_gap_top3_spans(lp, lk, p_c, sl["active_steps"], sl["full_silent_bar"], s["lead"])
        for s, lp, p_c, lk, sl in zip(songs, ens_lps, ens_pcs, ens_paths, slices)
    ]
    ens_br_paths = [
        apply_silent_reranker_to_song(bridge_m, sp, lk, sl["full_silent_bar"], device, margin_tau=bridge_tau)[0]
        for sp, lk, sl in zip(b_spans_ens, ens_paths, slices)
    ]
    ens_ev = eval_v8_preds(songs, ens_paths, ens_lps, ens_pcs)
    ens_br_ev = eval_v8_preds(songs, ens_br_paths, ens_lps, ens_pcs)
    ens_br_boot = paired_song_bootstrap(songs, v4_p36, [chord24_to_36(p) for p in ens_br_paths], n_boot=1000, seed=42)

    def _ms(vals):
        return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]

    summary_3seed = {
        "v8_viterbi_mm": _ms([seed_res[f"s{s}"]["v8_viterbi"]["mm_macro"] for s in SEEDS]),
        "v8_viterbi_chgF1": _ms([seed_res[f"s{s}"]["v8_viterbi"]["exact_chgF1"] for s in SEEDS]),
        "v8_viterbi_dense": _ms([seed_res[f"s{s}"]["v8_viterbi"]["dense_micro"] for s in SEEDS]),
        "v8_viterbi_full_sil_correct": _ms([seed_res[f"s{s}"]["v8_viterbi_slices"]["full_silent_bar"]["correct_slots"] for s in SEEDS]),
        "v8_plus_bridge_mm": _ms([seed_res[f"s{s}"]["v8_plus_bridge"]["mm_macro"] for s in SEEDS]),
        "v8_plus_bridge_chgF1": _ms([seed_res[f"s{s}"]["v8_plus_bridge"]["exact_chgF1"] for s in SEEDS]),
        "v8_plus_bridge_dense": _ms([seed_res[f"s{s}"]["v8_plus_bridge"]["dense_micro"] for s in SEEDS]),
        "v8_plus_bridge_full_sil_correct": _ms([seed_res[f"s{s}"]["v8_plus_bridge_slices"]["full_silent_bar"]["correct_slots"] for s in SEEDS]),
    }
    return {
        "split_label": split_label,
        "V4_control": {"eval": v4_ev, "slices": v4_sl["slices"], "hold_collapse": v4_sl["long_4plus_hold_collapse"]},
        "V4_plus_bridge": {"eval": v4_br_ev, "slices": v4_br_sl["slices"], "hold_collapse": v4_br_sl["long_4plus_hold_collapse"]},
        "V8_CRF_3seed": seed_res,
        "V8_CRF_3seed_summary": summary_3seed,
        "V8_CRF_3seed_ensemble": {"raw": ens_ev, "plus_bridge": ens_br_ev, "plus_bridge_boot_vs_v4": ens_br_boot},
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v4_m, v4_b = load_v4_checkpoint(V4_CKPT)
    v4_m = v4_m.to(device).eval()

    bridge_m, bridge_b = load_silent_reranker_checkpoint(V8_BRIDGE_CKPT)
    bridge_m = bridge_m.to(device).eval()
    bridge_tau = float(bridge_b.get("margin_tau", 0.12))

    v8_models = {}
    for sd in SEEDS:
        m, _ = load_v8_crf_checkpoint(CKPT_DIR / f"V8_CRF_OOF_KD_s{sd}.pt")
        v8_models[sd] = m.to(device).eval()

    cache = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)
    val_songs, test_songs = cache["val"], cache["test"]
    inner = json.loads((V5_OUT / "val_inner_split.json").read_text(encoding="utf-8"))
    hold_set = set(inner["val_hold_piece_ids"])
    val_hold_songs = [s for s in val_songs if s["piece_id"] in hold_set]

    res_hold = eval_split_full("POP909_VAL_HOLD_43", val_hold_songs, v4_m, v4_b, v8_models, bridge_m, bridge_tau, device)
    res_val = eval_split_full("POP909_VAL_ALL_86", val_songs, v4_m, v4_b, v8_models, bridge_m, bridge_tau, device)
    res_test = eval_split_full("POP909_old_test_86_recomparison", test_songs, v4_m, v4_b, v8_models, bridge_m, bridge_tau, device)

    rwc_blob = torch.load(RWC_CACHE, map_location="cpu", weights_only=False)
    res_rwc = eval_split_full("RWC_Pop_61_recomparison", rwc_blob["songs"], v4_m, v4_b, v8_models, bridge_m, bridge_tau, device)

    for nm, obj in [("VAL_HOLD(43)", res_hold), ("VAL_ALL(86)", res_val), ("POP909_TEST_RECOMP(86)", res_test), ("RWC_POP_RECOMP(61)", res_rwc)]:
        v4e = obj["V4_control"]["eval"]
        v4be = obj["V4_plus_bridge"]["eval"]
        s3 = obj["V8_CRF_3seed_summary"]
        e3 = obj["V8_CRF_3seed_ensemble"]["plus_bridge"]
        print(f"=== {nm} ===", flush=True)
        print(f"  V4           : mm={v4e['mm_macro']} chgF1={v4e['exact_chgF1']} dense={v4e['dense_micro']} top3={v4e['top3_marg']} sil={obj['V4_control']['slices']['full_silent_bar']['correct_slots']}", flush=True)
        print(f"  V4+Bridge    : mm={v4be['mm_macro']} chgF1={v4be['exact_chgF1']} dense={v4be['dense_micro']} sil={obj['V4_plus_bridge']['slices']['full_silent_bar']['correct_slots']}", flush=True)
        print(f"  V8_CRF (3s)  : mm={s3['v8_viterbi_mm']} chgF1={s3['v8_viterbi_chgF1']} dense={s3['v8_viterbi_dense']} sil={s3['v8_viterbi_full_sil_correct']}", flush=True)
        print(f"  V8_CRF+Br(3s): mm={s3['v8_plus_bridge_mm']} chgF1={s3['v8_plus_bridge_chgF1']} dense={s3['v8_plus_bridge_dense']} sil={s3['v8_plus_bridge_full_sil_correct']}", flush=True)
        print(f"  V8_Ens+Br    : mm={e3['mm_macro']} chgF1={e3['exact_chgF1']} dense={e3['dense_micro']} top3={e3['top3_marg']} boot_vs_v4={obj['V8_CRF_3seed_ensemble']['plus_bridge_boot_vs_v4']['delta_mm_macro']}", flush=True)

    out_obj = {
        "val_hold_43": res_hold,
        "val_all_86": res_val,
        "pop909_old_test_86_recomparison": res_test,
        "rwc_pop_61_recomparison": res_rwc,
    }
    p_out = OUT_DIR / "v8_crf_synergy_and_locked_recomparison.json"
    p_out.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {p_out}", flush=True)


if __name__ == "__main__":
    main()
