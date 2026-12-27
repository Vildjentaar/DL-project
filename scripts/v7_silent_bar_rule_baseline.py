"""Evaluate a validation-only rule for reranking V4 chords in silent bars."""

import json
from pathlib import Path

import numpy as np
import torch

from songgen.cover.lead_harmony import chord24_to_36
from songgen.cover.lead_harmony_v4 import boundary_guided_rerank, load_v4_checkpoint
from v4_stage2_experiments import eval_val_detailed
from v4_stage3_multiseed_and_slices import DIRB_CFG
from v5_stage1_protocol_and_calibration_audit import EXPECTED_V4_SHA, V4_CKPT, raw_logits_and_pchg, sha256_file
from v5_stage2_solution_a_ablations import V5_CACHE_PT
from v5_stage3_solution_b_and_multiseed import normalize_logp
from v6_stage1_top3_and_sparse_subtypes import compute_slot_activity_subtypes


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/arrangement_lead_harmony_v7/local_rule_baseline.json"


def candidate_support(logp, baseline, change, activity, silent):
    """Use up to one active melody anchor on each side of each silent slot."""
    anchors = np.flatnonzero(activity > 0)
    slots = np.flatnonzero(silent)
    candidates = np.argsort(-logp[slots], axis=1, kind="stable")[:, :3]
    support = np.zeros(candidates.shape, dtype=float)
    for row, slot in enumerate(slots):
        index = np.searchsorted(anchors, slot)
        for neighbor in anchors[max(0, index - 1):index + 1]:
            distance = abs(int(neighbor) - int(slot))
            if distance > 8:
                continue
            left, right = sorted((neighbor, slot))
            # The boundary score belongs to the transition into its slot.
            continuity = 1.0 - float(change[left + 1:right + 1].max())
            chord = baseline[neighbor]
            confidence = float(np.exp(logp[neighbor, chord]))
            exact = candidates[row] == chord
            same_root = candidates[row] // 2 == chord // 2
            support[row] += ((exact + 0.25 * same_root) * confidence * continuity
                             * np.exp(-distance / 4.0))
    return slots, candidates, support


def rerank(logp, baseline, silent, evidence, weight):
    slots, candidates, support = evidence
    result = baseline.copy()
    # The existing boundary decoder can occasionally pick outside raw top-3.
    # Keep its decision in those cases and when there is no melody evidence.
    eligible = np.any(candidates == baseline[slots, None], axis=1) & (support.max(axis=1) > 0)
    scores = logp[slots[:, None], candidates] + weight * support
    # Keep the locked decoder's choice unless the rule clears its margin.
    base_scores = logp[slots, baseline[slots]][:, None]
    scores -= base_scores + 0.15 * (candidates != baseline[slots, None])
    winners = candidates[np.arange(len(slots)), scores.argmax(axis=1)]
    result[slots[eligible]] = winners[eligible]
    if not np.array_equal(result[~silent], baseline[~silent]):
        raise AssertionError("Reranking altered an active melody bar")
    return result


def metrics(songs, predictions, baseline, masks):
    scores = eval_val_detailed(songs, predictions)
    silent_valid = [mask & (song["majmin"] >= 0) for song, mask in zip(songs, masks)]
    correct = sum(int(((pred == song["majmin"]) & valid).sum())
                  for song, pred, valid in zip(songs, predictions, silent_valid))
    total = sum(int(valid.sum()) for valid in silent_valid)
    scores.update(silent_correct=correct, silent_slots=total, silent_accuracy=correct / total,
                  changed_slots=sum(int((pred != base).sum()) for pred, base in zip(predictions, baseline)),
                  changed_outside_silent_bars=sum(int(((pred != base) & ~mask).sum())
                                                   for pred, base, mask in zip(predictions, baseline, masks)))
    return scores


def main():
    if sha256_file(V4_CKPT) != EXPECTED_V4_SHA:
        raise ValueError("V4 checkpoint does not match the locked SHA-256")
    split = json.loads((ROOT / "outputs/arrangement_lead_harmony_v5/val_inner_split.json").read_text(encoding="utf-8"))
    # Existing repository cache is trusted local data. Only its VAL records are used.
    songs = torch.load(V5_CACHE_PT, map_location="cpu", weights_only=False)["val"]
    if len(songs) != 86:
        raise ValueError("Expected the original 86 validation compositions")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_v4_checkpoint(V4_CKPT)
    logits, changes = raw_logits_and_pchg(model.to(device), songs, state["feature_mode"], device)
    logps = normalize_logp(logits)
    types = [compute_slot_activity_subtypes(song) for song in songs]
    silent = [row["sparse_empty_full_bar"] for row in types]
    locked = [boundary_guided_rerank(lp, change, **DIRB_CFG) for lp, change in zip(logps, changes)]
    evidence = [candidate_support(lp, base, change, row["active_steps"], mask)
                for lp, base, change, row, mask in zip(logps, locked, changes, types, silent)]
    by_split = {}
    for name in ("dev", "hold"):
        ids = set(split[f"val_{name}_piece_ids"])
        by_split[name] = [i for i, song in enumerate(songs) if song["piece_id"] in ids]
        if len(by_split[name]) != 43:
            raise ValueError(f"Expected 43 compositions in VAL_{name.upper()}")
    if set(by_split["dev"]) & set(by_split["hold"]):
        raise ValueError("Validation parts overlap")
    baseline = [chord24_to_36(x) for x in locked]

    def evaluate(part, predictions):
        indices = by_split[part]
        return metrics(*([values[i] for i in indices] for values in (songs, predictions, baseline, silent)))

    def predict(weight):
        return [chord24_to_36(rerank(lp, base, mask, ev, weight))
                for lp, base, mask, ev in zip(logps, locked, silent, evidence)]

    dev_base = evaluate("dev", baseline)
    dev_candidates = []
    for weight in (0.5, 1.0, 2.0, 4.0):
        dev_candidates.append({"weight": weight, **evaluate("dev", predict(weight))})
    eligible = [row for row in dev_candidates if row["exact_chg_f1"] >= dev_base["exact_chg_f1"]
                and row["mm_macro"] >= dev_base["mm_macro"]
                and row["silent_accuracy"] > dev_base["silent_accuracy"]]
    selected = max(eligible, key=lambda row: (row["silent_accuracy"], row["exact_chg_f1"], -row["weight"]),
                   default=None)
    hold_base = evaluate("hold", baseline)
    hold_selected = evaluate("hold", predict(selected["weight"])) if selected else None
    report = {
        "scope": "Previously used internal POP909 validation only; no evaluation on TEST",
        "checkpoint_sha256": EXPECTED_V4_SHA, "device": str(device),
        "validation_dev_baseline": dev_base,
        "validation_dev_candidates": dev_candidates,
        "selected_weight": selected["weight"] if selected else None,
        "validation_hold_baseline": hold_base,
        "validation_hold_selected": hold_selected,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
