"""Fit the lead attack rhythm on isolated electric-guitar MIDI phrases."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from songgen.cover.lead_rhythm import GAPS, LeadRhythm, rhythm_features
from train_lead_articulation import metal_phrases
from train_tab_performance import song_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.manual_seed(95)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    rows = [[],[],[]]
    songs = [set(),set(),set()]
    for title, phrase in metal_phrases(args.root):
        split = song_fold(title)
        for i in range(3,len(phrase)-1):
            pitches = [p for _,_,p in phrase[i-3:i+1]]
            times = [t for t,_,_ in phrase[i-3:i+1]]
            gap = phrase[i+1][0]-times[-1]
            if not 0.8<=gap<=16.3:
                continue
            target = np.abs(GAPS-gap).argmin()
            repeat = np.abs(GAPS-times[-1]+times[-2]).argmin()
            rows[split].append((rhythm_features(times,pitches),target,repeat))
            songs[split].add(title)
    data = [tuple(torch.as_tensor(np.asarray(field),device=device) for field in zip(*fold)) for fold in rows]
    train,y,_ = data[0]
    valid,vy,_ = data[1]
    test,ty,repeat = data[2]
    model=LeadRhythm().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0016)
    best=None
    for epoch in range(1,51):
        for indices in torch.randperm(len(train),device=device).split(768):
            loss=cross_entropy(model(train[indices]),y[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            error=float(cross_entropy(model(valid),vy))
        if best is None or error<best[0]:
            best=(error,epoch,deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    report={"songs_by_split":list(map(len,songs)),"examples_by_split":list(map(len,rows)),"epoch":best[1]}
    with torch.inference_mode():
        logits=model(test)
        gaps=torch.as_tensor(GAPS,device=device)
        for label,predicted in (("learned",logits.argmax(-1)),("most_common",y.bincount().argmax()),("repeat_previous",repeat)):
            report[label]={"accuracy":float((predicted==ty).float().mean()),
                           "mae_sixteenths":float((gaps[predicted]-gaps[ty]).abs().float().mean())}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.cpu() for k,v in best[2].items()},args.out/"lead_rhythm.pt")
    (args.out/"lead_rhythm_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
