"""Train and compare a recurrent guitar fingering and technique model on SynthTab."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy
from torch.nn.utils.rnn import pad_sequence

from songgen.cover.tab_performance import TECHNIQUES
from songgen.cover.tab_sequence import TabSequence, decode_paths, phrase_inputs, physical_scores, sequence_nll
from train_tab_performance import f1, song_fold, tab_tracks


def phrases(attacks):
    result = []
    for _, chord in sorted(attacks.items()):
        # Stop at chord changes or substantial rests, instead of joining
        # distant notes merely because both were played alone.
        if len(chord) != 1:
            if len(result) >= 4:
                yield result
            result = []
            continue
        note = chord[0]
        if result and (note[0]-result[-1][1] > 8 or len(result) >= 24):
            if len(result) >= 4:
                yield result
            result = []
        result.append(note)
    if len(result) >= 4:
        yield result


def load_data(path):
    splits = [[], [], []]
    titles = [set(), set(), set()]
    for title, attacks, tuning in tab_tracks(path):
        split = song_fold(title)
        for phrase in phrases(attacks):
            x, frets = phrase_inputs([row[:3] for row in phrase], tuning)
            target = np.array([row[3] for row in phrase])
            tags = np.array([row[4] for row in phrase])
            splits[split].append(tuple(torch.from_numpy(item) for item in (x, frets, target, tags)))
            titles[split].add(title)
    return splits, [len(group) for group in titles]


def batches(rows, device, shuffle=False):
    order = torch.randperm(len(rows)) if shuffle else torch.arange(len(rows))
    for group in order.split(160):
        items = [rows[i] for i in group]
        lengths = torch.tensor([len(row[0]) for row in items], device=device)
        data = [pad_sequence(list(field), batch_first=True).to(device) for field in zip(*items)]
        valid = torch.arange(data[0].shape[1], device=device)[None, :] < lengths[:, None]
        yield *data, lengths, valid


@torch.inference_mode()
def evaluate(model, rows, device, *, alpha=None, thresholds=None):
    model.eval()
    alternatives = (0.0, 0.35, 0.7, 1.3, 2.5, 5.0) if alpha is None else (alpha,)
    hits = np.zeros(len(alternatives), dtype=int)
    exact = np.zeros(len(alternatives), dtype=int)
    physical_hits = physical_exact = low_hits = notes = transition_hits = transition_n = 0
    predictions, labels = [], []
    for x, frets, target, tags, lengths, valid in batches(rows, device):
        nodes, edge, technique = model(x, frets, lengths)
        prior, movement, playable = physical_scores(frets)
        hand = decode_paths(prior, movement, lengths)
        match = hand.eq(target) & valid
        physical_hits += int(match.sum())
        physical_exact += int((match|~valid).all(-1).sum())
        lowest = frets.masked_fill(~playable, 10000).argmin(-1)
        low_hits += int(((lowest == target)&valid).sum())
        for index, strength in enumerate(alternatives):
            pred = decode_paths(nodes+strength*prior, edge+strength*movement, lengths)
            match = pred.eq(target)&valid
            hits[index] += int(match.sum())
            exact[index] += int((match|~valid).all(-1).sum())
            if alpha is not None:
                pred_change = pred[:, 1:] != pred[:, :-1]
                true_change = target[:, 1:] != target[:, :-1]
                transition_hits += int(((pred_change == true_change)&valid[:, 1:]).sum())
                transition_n += int(valid[:, 1:].sum())
        notes += int(valid.sum())
        predictions.append(technique[valid].sigmoid())
        labels.append(tags[valid])
    index = int(hits.argmax())
    alpha = alternatives[index]
    prediction, label = torch.cat(predictions), torch.cat(labels)
    if thresholds is None:
        grid = torch.arange(0.15, 0.91, 0.05, device=device)
        scores = torch.stack([f1(prediction >= cutoff, label) for cutoff in grid])
        thresholds = grid[scores.argmax(0)]
        thresholds[label.sum(0) < 8] = 1.1
    classified = prediction >= thresholds
    precision = (classified&label).sum(0)/classified.sum(0).clamp_min(1)
    metrics = {
        "notes": notes, "phrases": len(rows),
        "string_accuracy": int(hits[index])/notes,
        "whole_phrase_accuracy": int(exact[index])/len(rows),
        "physical_string_accuracy": physical_hits/notes,
        "physical_whole_phrase_accuracy": physical_exact/len(rows),
        "lowest_fret_accuracy": low_hits/notes,
        "technique_f1": dict(zip(TECHNIQUES, f1(classified, label).tolist())),
        "technique_precision": dict(zip(TECHNIQUES, precision.tolist())),
        "technique_positives": dict(zip(TECHNIQUES, label.sum(0).tolist())),
    }
    if transition_n:
        metrics["string_change_accuracy"] = transition_hits/transition_n
    return metrics, alpha, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", default=18, type=int)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (training, validation, test), songs = load_data(args.archive)
    tags = torch.cat([phrase[-1] for phrase in training]).to(device)
    positive = tags.sum(0)
    weights = ((len(tags)-positive)/positive.clamp_min(1)).sqrt().clamp(1, 20)
    model = TabSequence().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025)
    best = None
    for epoch in range(1, args.epochs+1):
        model.train()
        for x, frets, target, techniques, lengths, valid in batches(training, device, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            nodes, edges, technique = model(x, frets, lengths)
            loss = sequence_nll(nodes, edges, target, valid)
            loss += 0.4*cross_entropy(nodes[valid], target[valid])
            loss += 0.5*binary_cross_entropy_with_logits(technique[valid], techniques[valid].float(),
                                                         pos_weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        metrics, alpha, thresholds = evaluate(model, validation, device)
        objective = metrics["string_accuracy"] + 0.30*metrics["whole_phrase_accuracy"]
        if best is None or objective > best[0]:
            best = objective, deepcopy(model.state_dict()), alpha, thresholds, epoch, metrics
        print(f"epoch={epoch} validation_string={metrics['string_accuracy']:.4f} "
              f"phrase={metrics['whole_phrase_accuracy']:.4f}", flush=True)
    model.load_state_dict(best[1])
    metrics, _, _ = evaluate(model, test, device, alpha=best[2], thresholds=best[3])
    # Meet a precision floor on the validation partition before sending
    # technique predictions into the instrument.
    active = [best[5]["technique_precision"][tag] >= 0.40 and best[5]["technique_f1"][tag] >= 0.20
              for tag in TECHNIQUES]
    supported = metrics["string_accuracy"] > max(metrics["physical_string_accuracy"], metrics["lowest_fret_accuracy"])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"songs_by_split": songs, "train_notes": len(tags), "train_phrases": len(training),
              "epoch": best[4], "physical_prior": best[2], "validation": best[5], "test": metrics,
              "string_model_beats_heuristics": supported, "active_techniques": dict(zip(TECHNIQUES, active))}
    torch.save({"weights": {name: value.cpu() for name, value in best[1].items()}, "alpha": best[2],
                "thresholds": best[3].tolist(), "active_techniques": active},
               args.output/"tab_sequence.pt")
    (args.output/"tab_sequence_evaluation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
