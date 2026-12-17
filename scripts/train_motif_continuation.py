"""Supervise four-note guitar motif continuations on held-out SynthTab songs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from songgen.cover.motif_continuation import RADIUS, MotifContinuation, features
from train_tab_performance import song_fold, tab_tracks
from train_tab_sequence import phrases


def data(archive, device):
    groups = [[], [], []]
    songs = [set(), set(), set()]
    for title, attacks, _ in tab_tracks(archive):
        fold = song_fold(title)
        for line in phrases(attacks):
            for start in range(0, len(line)-7, 4):
                sequence = [note[2] for note in line[start:start+8]]
                seed = sequence[:4]
                if len(set(seed)) < 2 or any(abs(b-a)>RADIUS for a, b in zip(sequence, sequence[1:])):
                    continue
                groups[fold].append((np.stack([features(seed, sequence[:4+i], i) for i in range(4)]),
                                     np.diff(sequence)[3:] + RADIUS,
                                     np.asarray([note[0]-line[start+4][0] for note in line[start+4:start+8]])))
                songs[fold].add(title)
    arrays = [(torch.as_tensor(np.concatenate(x), device=device),
               torch.as_tensor(np.concatenate(y), device=device, dtype=torch.long),
               torch.as_tensor(np.stack(rhythm), device=device,dtype=torch.float32))
              for x,y,rhythm in (zip(*group) for group in groups)]
    return arrays, [len(group) for group in songs]


@torch.no_grad()
def measure(model, data, training):
    x,y,_ = data
    logits = model(x)
    prediction = logits.argmax(-1)
    most = int(training[1].bincount().argmax())
    return {"phrases": len(y)//4,
            "next_interval_accuracy": float((prediction==y).float().mean()),
            "most_frequent_interval_accuracy": float((y==most).float().mean()),
            "absolute_error_semitones": float((prediction-y).abs().float().mean()),
            "most_frequent_error_semitones": float((most-y).abs().float().mean()),
            "cross_entropy": float(cross_entropy(logits,y))}


def retrieval(train, val, test):
    ref = torch.round(train[0][::4, :3]*12)
    tails = train[1].reshape(-1,4)-RADIUS
    configurations = [(scale, k) for scale in ([1,1,1], [1,1,2], [2,1,1]) for k in (1, 4, 12)]

    def evaluate(group, scale, k):
        seed = torch.round(group[0][::4, :3]*12)
        truth = group[1].reshape(-1,4)-RADIUS
        ranked = torch.topk(((seed[:,None]-ref[None]).abs()*scale).sum(-1), k, largest=False).indices
        possible = tails[ranked]
        # Pick a real continuation with the strongest agreement among nearby phrases.
        consensus = (possible[:,:,None]-possible[:,None,:]).abs().sum((2,3)).argmin(1)
        predicted = possible[torch.arange(len(seed),device=seed.device),consensus]
        error = (predicted.cumsum(1)-truth.cumsum(1)).abs().float().mean()
        repeat = torch.cat((seed,seed[:,:1]),dim=1)
        return {"phrases":len(seed),"pitch_mae_semitones":float(error),
                "repeated_motif_mae_semitones":float((repeat.cumsum(1)-truth.cumsum(1)).abs().float().mean()),
                "stationary_pitch_mae_semitones":float(truth.cumsum(1).abs().float().mean()),
                "next_interval_accuracy":float((predicted==truth).float().mean())}

    fitted = [(torch.tensor(scale,device=ref.device),k) for scale,k in configurations]
    scale,k=min(fitted,key=lambda item:evaluate(val,*item)["pitch_mae_semitones"])
    state={"reference":ref.cpu(),"endings":tails.cpu(),"rhythm":train[2].cpu(),
           "reference_scale":scale.cpu(),"neighbors":int(k)}
    return state,{"validation":evaluate(val,scale,k),"test":evaluate(test,scale,k)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (train,val,test), songs = data(args.archive, device)
    model = MotifContinuation().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = None
    for epoch in range(1, 21):
        for idx in torch.randperm(len(train[0]), device=device).split(256):
            loss = cross_entropy(model(train[0][idx]), train[1][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        metrics = measure(model,val,train)
        if best is None or metrics["cross_entropy"] < best[0]:
            best = metrics["cross_entropy"], deepcopy(model.state_dict()), epoch
    model.load_state_dict(best[1])
    result = {"songs_by_split":songs,"training_phrases":len(train[1])//4,"epoch":best[2],
              "validation":measure(model,val,train),"test":measure(model,test,train)}
    retrieval_state, retrieved = retrieval(train,val,test)
    result["phrase_retrieval"] = retrieved
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({key:value.cpu() for key,value in best[1].items()},args.out/"motif_neural_candidate.pt")
    torch.save(retrieval_state,args.out/"motif_continuation.pt")
    (args.out/"motif_continuation_evaluation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
