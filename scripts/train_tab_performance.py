"""Learn monophonic string/fret choices and articulation from SynthTab JAMS."""

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from songgen.cover.tab_performance import TabPerformance, TECHNIQUES, features


def tab_tracks(path):
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".jams"):
                continue
            title = name.split("/")[-2].split("__")[0].casefold()
            title = re.sub(r"\s*(?:\(\d+\)|- gp\d)\s*$", "", title)
            title = re.sub(r"\s*\(\d+\)\s*$", "", title)
            document = json.loads(archive.read(name))
            tuning, attacks = {}, defaultdict(list)
            for lane in document["annotations"]:
                if lane["namespace"] != "note_tab":
                    continue
                string = int(lane["sandbox"]["string_index"])-1
                root = int(lane["sandbox"]["open_tuning"])
                tuning[string] = root
                for item in lane["data"]:
                    value = item["value"]
                    fret = int(value["fret"])
                    if not 0 <= fret <= 24 or value.get("dead_note", False):
                        continue
                    start = float(item["time"])/240
                    end = start + float(item["duration"])/240
                    attacks[start].append((start, end, root+fret, string,
                                           [bool(value.get(tag, False)) for tag in TECHNIQUES]))
            if set(tuning) != set(range(6)):
                continue
            yield title, attacks, tuple(tuning[i] for i in range(6))


def song_fold(title):
    bucket = int.from_bytes(sha256(title.encode()).digest()[:4], "big") % 10
    return 2 if bucket < 2 else 1 if bucket == 2 else 0


def tracks(path):
    for title, attacks, tuning in tab_tracks(path):
        single = [chord[0] for _, chord in sorted(attacks.items()) if len(chord) == 1]
        if len(single) < 8:
            continue
        x, allowed = features([row[:3] for row in single], tuning)
        yield title, x, allowed, np.asarray([row[3] for row in single]), np.asarray([row[4] for row in single])


def data(path, device):
    folds = [[], [], []]
    songs = [set(), set(), set()]
    for title, *track in tracks(path):
        split = song_fold(title)
        folds[split].append(track)
        songs[split].add(title)
    return [tuple(torch.as_tensor(np.concatenate(col), device=device) for col in zip(*rows))
            for rows in folds], [len(fold) for fold in songs]


def f1(pred, truth):
    return 2*(pred & truth).sum(0)/(pred.sum(0)+truth.sum(0)).clamp_min(1)


@torch.no_grad()
def evaluate(model, dataset, thresholds=None, string_prior=None):
    x, allowed, strings, labels = dataset
    finger, tech = model(x, allowed)
    if thresholds is None:
        choices = torch.arange(0.15, 0.91, 0.05, device=x.device)
        scores = torch.stack([f1(tech.sigmoid() >= cut, labels) for cut in choices])
        thresholds = choices[scores.argmax(0)]
        thresholds[labels.sum(0) < 8] = 1.1
    # The highest playable string produces the lowest fret for six-string tuning.
    nearest_fret = allowed.int().argmax(-1)
    bare = finger.argmax(-1)
    lower_fret = torch.arange(6, device=x.device)[None, :] == nearest_fret[:, None]
    if string_prior is None:
        choices = (0.0, 0.35, 0.7, 1.0, 1.5, 2.0, 3.0)
        string_prior = max(choices, key=lambda weight:
                           float(((finger+weight*lower_fret).argmax(-1) == strings).float().mean()))
    predicted = (finger+string_prior*lower_fret).argmax(-1)
    return {"notes": len(x), "string_accuracy": float((predicted == strings).float().mean()),
            "unregularized_string_accuracy": float((bare == strings).float().mean()),
            "lowest_fret_accuracy": float((nearest_fret == strings).float().mean()),
            "technique_f1": dict(zip(TECHNIQUES, f1(tech.sigmoid() >= thresholds, labels).tolist())),
            "technique_positives": dict(zip(TECHNIQUES, labels.sum(0).tolist()))}, thresholds, string_prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (training, validation, test), song_counts = data(args.archive, device)
    net = TabPerformance().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    x, allowed, strings, labels = training
    weights = ((len(x)-labels.sum(0))/labels.sum(0).clamp_min(1)).clamp(1, 20)
    best = None
    for epoch in range(16):
        for indices in torch.randperm(len(x), device=device).split(768):
            finger, tech = net(x[indices], allowed[indices])
            loss = cross_entropy(finger, strings[indices])
            loss += binary_cross_entropy_with_logits(tech, labels[indices].float(), pos_weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scores, thresholds, string_prior = evaluate(net, validation)
        quality = scores["string_accuracy"] + np.mean(list(scores["technique_f1"].values()))
        if best is None or quality > best[0]:
            best = quality, deepcopy(net.state_dict()), thresholds, epoch+1, string_prior
    net.load_state_dict(best[1])
    result, _, _ = evaluate(net, test, best[2], best[4])
    report = {"songs_by_split": song_counts, "training_notes": len(x), "epoch": best[3],
              "string_prior": best[4], "test": result}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": {key: value.cpu() for key, value in best[1].items()},
                "thresholds": best[2].tolist(), "string_prior": best[4]}, args.output/"tab_performance.pt")
    (args.output/"tab_evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
