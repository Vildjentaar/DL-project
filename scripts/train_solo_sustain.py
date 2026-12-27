"""Learn the held fraction of a lead guitar note from annotated tablature."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import l1_loss, smooth_l1_loss

from songgen.cover.solo import SoloSustain, sustain_features
from train_tab_performance import song_fold, tab_tracks
from train_tab_sequence import phrases


def examples(archive):
    rows = [[], [], []]
    songs = [set(), set(), set()]
    for title, attacks, _ in tab_tracks(archive):
        fold = song_fold(title)
        for phrase in phrases(attacks):
            for i, ((start, end, pitch, *_), (following, *rest)) in enumerate(zip(phrase, phrase[1:])):
                gap = following-start
                if not 1 <= gap <= 16 or end <= start:
                    continue
                prior_gap = start-phrase[i-1][0] if i else gap
                interval = pitch-phrase[i-1][2] if i else 0
                x = sustain_features(gap, prior_gap, interval, start%16 >= 8, i/(len(phrase)-1), False)
                rows[fold].append((x, min(1.0, (end-start)/gap)))
                songs[fold].add(title)
    return rows, list(map(len, songs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, songs = examples(args.archive)
    print(f"songs by split: {songs}, notes: {list(map(len, rows))}", flush=True)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = [
        (torch.as_tensor(np.asarray(xs), device=device, dtype=torch.float32),
         torch.as_tensor(ys, device=device, dtype=torch.float32))
        for xs, ys in (zip(*group) for group in rows)
    ]
    model = SoloSustain().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = None
    for epoch in range(1, 31):
        for indices in torch.randperm(len(x_train), device=device).split(2048):
            loss = smooth_l1_loss(model(x_train[indices]).flatten(), y_train[indices], beta=0.1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            error = float(l1_loss(model(x_val).flatten(), y_val))
        if best is None or error < best[0]:
            best = (error, epoch, deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    with torch.inference_mode():
        guess = model(x_test).flatten()
        report = {
            "songs_by_split": songs,
            "notes_by_split": list(map(len, rows)),
            "epoch": best[1],
            "test_mae": float(l1_loss(guess, y_test)),
            "test_fixed_82_percent_mae": float((y_test-0.82).abs().mean()),
            "test_training_median_mae": float((y_test-y_train.median()).abs().mean()),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in best[2].items()}, args.out/"solo_sustain.pt")
    (args.out/"solo_sustain_evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
