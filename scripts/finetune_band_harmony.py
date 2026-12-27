"""Fine-tune the harmony heads on song-disjoint POP909-CL chord labels."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_band_chords import load_pieces
from songgen.cover.band_cover import load_planner
from songgen.cover.band_train import partitions, transpose_pitch


def split_pieces(pieces, device):
    assigned = {"test": [], "validation": [], "train": []}
    for piece in pieces:
        bucket = int.from_bytes(sha256(piece[0].encode()).digest()[:4], "big") % 100
        assigned["test" if bucket < 15 else "validation" if bucket < 30 else "train"].append(piece)
    splits, manifest, excluded = {}, {}, {}
    reserved = set()
    for name, group in assigned.items():
        kept = [(path, phrases, windows) for path, phrases, windows in group if not phrases & reserved]
        excluded[name] = len(group) - len(kept)
        manifest[name] = [path for path, _, _ in kept]
        for _, phrases, _ in kept:
            reserved.update(phrases)
        columns = zip(*(window for _, _, windows in kept for window in windows))
        splits[name] = tuple(torch.as_tensor(np.stack(values), device=device) for values in columns)
        if len(splits[name]) != 3:
            raise ValueError(f"No eligible windows in {name}")
    return splits, manifest, excluded


def root_logits(logits):
    return logits.unflatten(-1, (12, 3)).logsumexp(-1)


def labeled_loss(logits, gold):
    count = (gold >= 0).sum().clamp_min(1)
    return F.cross_entropy(logits.flatten(0, 1), gold.flatten(), reduction="sum") / count


@torch.inference_mode()
def pop_metrics(model, data):
    x, roots, triads = data
    logits = torch.cat([model(batch)[0] for batch in x.split(128)])
    root = root_logits(logits)
    return {
        "root_accuracy": (root.argmax(-1)[roots >= 0] == roots[roots >= 0]).float().mean().item(),
        "triad_accuracy": (logits.argmax(-1)[triads >= 0] == triads[triads >= 0]).float().mean().item(),
        "root_nll": labeled_loss(root, roots).item(),
        "triad_nll": labeled_loss(logits, triads).item(),
    }


@torch.inference_mode()
def gigamidi_metrics(model, data):
    x, chords, _, style = data
    logits = torch.cat([model(batch, tags)[0] for batch, tags in zip(x.split(128), style.split(128))])
    return {"proxy_chord_nll": labeled_loss(logits, chords).item(),
            "proxy_root_accuracy": (root_logits(logits).argmax(-1)[chords >= 0]
                                    == chords[chords >= 0] // 3).float().mean().item()}


def fit(base, pop, giga, epochs, replay_weight):
    torch.manual_seed(42)
    device = pop["train"][0].device
    candidate = deepcopy(base)
    candidate.requires_grad_(False)
    candidate.chords.requires_grad_(True)
    candidate.relative_chords.requires_grad_(True)
    # Keep frozen layers and the groove path in inference mode throughout fitting.
    candidate.eval()
    optimizer = torch.optim.AdamW(
        (p for p in candidate.parameters() if p.requires_grad), lr=0.001, weight_decay=0.01)
    pop_x, roots, triads = pop["train"]
    giga_x, giga_chords, _, _ = giga[0]
    with torch.no_grad():
        reference = torch.cat([base(batch)[0].softmax(-1) for batch in giga_x.split(128)])
    base_giga = gigamidi_metrics(base, giga[1])["proxy_chord_nll"]
    best, selected, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(pop_x), device=device).split(96):
            shift = int(torch.randint(12, ()).item())
            x = transpose_pitch(pop_x[ids], shift)
            root = torch.where(roots[ids] >= 0, (roots[ids] + shift) % 12, -100)
            triad = torch.where(triads[ids] >= 0, (triads[ids] + 3 * shift) % 36, -100)
            logits = candidate(x)[0]
            replay = torch.randint(len(giga_x), (64,), device=device)
            replay_logits = candidate(giga_x[replay])[0]
            distillation = F.kl_div(replay_logits.log_softmax(-1), reference[replay],
                                    reduction="none").sum(-1).mean()
            loss = labeled_loss(root_logits(logits), root) + labeled_loss(logits, triad)
            loss += labeled_loss(replay_logits, giga_chords[replay])
            optimizer.zero_grad(set_to_none=True)
            (loss + replay_weight * distillation).backward()
            optimizer.step()
        pop_val = pop_metrics(candidate, pop["validation"])
        giga_val = gigamidi_metrics(candidate, giga[1])
        history.append({"epoch": epoch, "pop909": pop_val, "gigamidi": giga_val})
        score = pop_val["root_nll"] + pop_val["triad_nll"]
        if score < best and giga_val["proxy_chord_nll"] <= base_giga + 0.03:
            best, selected = score, (epoch, deepcopy(candidate.state_dict()))
        print(f"KLD {replay_weight:g} | epoch {epoch}/{epochs} | validation {score:.4f} | "
              f"GigaMIDI {giga_val['proxy_chord_nll']:.4f}", flush=True)
    return best, selected, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "manifest", "data", "fixed_eval", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pieces, excluded = load_pieces(args.archive, args.manifest)
    pop, manifest, overlap = split_pieces(pieces, device)
    giga = partitions(args.data, args.fixed_eval, device)
    base = load_planner(args.checkpoint).to(device)
    best = float("inf")
    selected = None
    trials = {}
    print(f"V3 GigaMIDI validation proxy chord NLL: {gigamidi_metrics(base, giga[1])['proxy_chord_nll']:.4f}",
          flush=True)
    for weight in (6.0, 16.0):
        score, trial, trials[str(weight)] = fit(base, pop, giga, args.epochs, weight)
        if trial and score < best:
            best, selected = score, (weight, *trial)
    if selected is None:
        raise RuntimeError("No validation checkpoint preserved GigaMIDI proxy harmony within tolerance")
    weight, epoch, state = selected
    tuned = deepcopy(base)
    tuned.load_state_dict(state)
    x, _, _, tags = giga[2]
    with torch.inference_mode():
        for batch, style in zip(x.split(128), tags.split(128)):
            torch.testing.assert_close(base(batch, style)[1], tuned(batch, style)[1], atol=0, rtol=0)
    report = {
        "device": str(device),
        "pop909_excluded_before_split": dict(excluded),
        "pop909_phrase_overlap_excluded": overlap,
        "pop909_split_counts": {name: {"songs": len(manifest[name]), "windows": len(data[0])}
                                for name, data in pop.items()},
        "pop909_test": {"v3": pop_metrics(base, pop["test"]), "fine_tuned": pop_metrics(tuned, pop["test"])},
        "gigamidi_test": {"v3": gigamidi_metrics(base, giga[2]), "fine_tuned": gigamidi_metrics(tuned, giga[2])},
        "gigamidi_groove_logits_identical_on_test": True,
        "validation_selected": {"replay_weight": weight, "epoch": epoch, "giga_nll_tolerance": 0.03},
        "trials": trials,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["state_dict"] = {key: value.cpu() for key, value in state.items()}
    torch.save(checkpoint, args.out / "band_planner.pt")
    (args.out / "pop909_song_split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.out / "GigaMIDI_POP909_Harmony.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trials"}, indent=2))


if __name__ == "__main__":
    main()
