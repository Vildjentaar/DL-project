"""Train the groove adapter on every prepared shard, with labelled replay."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch
import torch.nn.functional as F

from songgen.cover.band_cover import load_planner
from songgen.cover.band_plan import STYLES
from songgen.cover.band_train import calibrate_groove, metrics, partitions, transpose_pitch


TRAINABLE = ("groove.", "rhythm_context.", "style_embedding.")


def batch_loss(model, x, groove, style, new_count):
    observed = groove >= 0
    prediction = model(x, style)[1]
    raw = F.binary_cross_entropy_with_logits(prediction, groove.clamp_min(0), reduction="none")
    losses = (raw * observed).sum((1, 2, 3)) / observed.sum((1, 2, 3)).clamp_min(1)
    replay = losses[new_count:]
    replay_weights = torch.where(style[new_count:] == STYLES["metal"], 2.0, 1.0)
    return 0.60 * losses[:new_count].mean() + 0.40 * (replay * replay_weights).sum() / replay_weights.sum()


def validation(model, data):
    x, chord, groove, style = data
    thresholds = calibrate_groove(model, x, groove, style, 128)
    by_style = {}
    for name in ("rock", "metal"):
        matching = style == STYLES[name]
        if matching.any():
            score = metrics(model, x[matching], chord[matching], groove[matching], style[matching],
                            128, thresholds=thresholds)
            by_style[name] = {"groove_f1": score["groove_calibrated_f1"], "groove_bce": score["groove_bce"]}
    overall = sum(item["groove_f1"] for item in by_style.values()) / len(by_style)
    return overall, by_style, thresholds


def test(model, baseline, data):
    x, chord, groove, style = data
    with torch.inference_mode():
        for xb, sb in zip(x.split(128), style.split(128)):
            torch.testing.assert_close(model(xb, sb)[0], baseline(xb, sb)[0], atol=0, rtol=0)
    result = {}
    for name in ("rock", "metal"):
        matching = style == STYLES[name]
        if matching.any():
            result[name] = {
                "windows": int(matching.sum()),
                "matched": metrics(model, *(v[matching] for v in data), 128,
                                   thresholds=model.groove_thresholds, by_role=True),
                "swapped": metrics(model, x[matching], chord[matching], groove[matching],
                                   3 - style[matching], 128, thresholds=model.groove_thresholds),
            }
    return result


def write_atomic(path, blob):
    temp = path.with_suffix(".partial")
    torch.save(blob, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "reference", "fixed_eval", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = torch.Generator(device=device).manual_seed(42)
    baseline = load_planner(args.checkpoint).to(device)
    model = deepcopy(baseline)
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(TRAINABLE))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.00025)
    train, val, holdout = partitions(args.reference, args.fixed_eval, device)
    pilot_x, _, pilot_groove, pilot_style = train
    pilot_indices = (pilot_style > 0).nonzero().flatten()
    # Score the baseline with its deployed thresholds before selecting a replacement.
    base_val = {}
    for name in ("rock", "metal"):
        mask = val[3] == STYLES[name]
        if mask.any():
            scores = metrics(baseline, *(v[mask] for v in val), 128, thresholds=baseline.groove_thresholds)
            base_val[name] = scores["groove_calibrated_f1"]
    best = sum(base_val.values()) / len(base_val)
    best_state, best_thresholds = deepcopy(model.state_dict()), baseline.groove_thresholds
    history, done = [], set()
    windows = best_windows = 0
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "training_state.pt"
    if state_path.exists():
        previous = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(previous["current"])
        optimizer.load_state_dict(previous["optimizer"])
        rng.set_state(previous["rng"].cpu())
        best, best_state = previous["best"], previous["best_state"]
        best_thresholds, best_windows = previous["thresholds"], previous["best_windows"]
        history, done, windows = previous["history"], set(previous["done"]), previous["windows"]

    def save_progress():
        nonlocal best, best_state, best_thresholds, best_windows
        score, by_style, thresholds = validation(model, val)
        if score > best:
            best, best_state, best_thresholds = score, deepcopy(model.state_dict()), thresholds
            best_windows = windows
        history.append({"shards": len(done), "windows_seen": windows, "validation": by_style})
        write_atomic(state_path, {
            "current": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.get_state(),
            "best": best, "best_state": best_state, "thresholds": best_thresholds,
            "best_windows": best_windows, "history": history, "done": sorted(done), "windows": windows,
        })
        print(f"Trained on {windows:,} new windows in {len(done)} shards, validation F1 {score:.4f}", flush=True)

    since_save = 0
    while True:
        available = sorted(p for p in args.shards.glob("*.npz") if p.with_suffix(".json").exists() and p.name not in done)
        for shard in available:
            with np.load(shard) as data:
                x = torch.as_tensor(data["x"], device=device, dtype=torch.float32)
                groove = torch.as_tensor(data["groove"], device=device, dtype=torch.float32)
                style = torch.as_tensor(data["style"], device=device, dtype=torch.long)
            for ids in torch.randperm(len(x), generator=rng, device=device).split(96):
                replay = pilot_indices[torch.randint(len(pilot_indices), (48,), generator=rng, device=device)]
                features = torch.cat((x[ids], pilot_x[replay]))
                shift = int(torch.randint(12, (), generator=rng, device=device))
                features = transpose_pitch(features, shift)
                loss = batch_loss(model, features, torch.cat((groove[ids], pilot_groove[replay])),
                                  torch.cat((style[ids], pilot_style[replay])), len(ids))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            windows += len(x)
            done.add(shard.name)
            since_save += 1
            if since_save >= 16:
                save_progress()
                since_save = 0
        summary = args.shards / "summary.json"
        if summary.exists() and not any(p.name not in done for p in args.shards.glob("*.npz")):
            break
        if since_save and not available:
            save_progress()
            since_save = 0
        sleep(5)
    if since_save:
        save_progress()
    contents = json.loads(summary.read_text(encoding="utf-8"))
    if windows != contents["counts"]["windows"]:
        raise ValueError("Prepared and trained window counts differ")
    _, _, final_thresholds = validation(model, val)
    model.groove_thresholds = final_thresholds
    final_test = test(model, baseline, holdout)
    model.load_state_dict(best_state)
    model.groove_thresholds = best_thresholds
    report = {
        "corpus": contents, "new_windows_trained": windows, "device": str(device),
        "selected_windows_seen": best_windows, "baseline_validation_f1": base_val,
        "validation_history": history, "v4_test": test(baseline, baseline, holdout),
        "all_windows_checkpoint_test": final_test, "validation_selected_test": test(model, baseline, holdout),
        "harmony_logits_identical_on_fixed_test": True,
    }
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    latest = dict(initial, state_dict=torch.load(state_path, weights_only=True, map_location="cpu")["current"],
                  groove_thresholds=final_thresholds)
    selected = dict(initial, state_dict={name: value.cpu() for name, value in best_state.items()},
                    groove_thresholds=best_thresholds)
    write_atomic(args.out / "band_planner_all_windows.pt", latest)
    write_atomic(args.out / "band_planner.pt", selected)
    (args.out / "GigaMIDI_Broad_Training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Finished: {windows:,} new windows; selected at {best_windows:,}", flush=True)


if __name__ == "__main__":
    main()
