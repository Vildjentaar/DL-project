"""Train and benchmark musical boundary detection using both human annotations."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.nn.utils.rnn import pad_sequence

from songgen.cover.section_boundaries import SectionBoundaries,bar_features,peaks


def annotations(encoded, *, motif_changes=False):
    value=encoded.decode("utf-8-sig").strip()
    groups=re.findall(r"([A-Za-z])(\d+)",value)
    if not groups or "".join(label+length for label,length in groups)!=value or any(int(length)==0 for _,length in groups):
        return None
    spans=np.cumsum([int(length) for _,length in groups])
    boundaries=set(spans[:-1].tolist())
    if motif_changes:
        changes={int(bar) for bar,first,second in zip(spans,groups,groups[1:]) if first[0]!=second[0]}
        return int(spans[-1]),boundaries,changes
    return int(spans[-1]),boundaries


def load(archive, *, motif_changes=False):
    splits=[[],[],[]]
    with ZipFile(archive) as z:
        names=set(z.namelist())
        for name in sorted(names):
            if not name.endswith("/human_label1.txt"):
                continue
            folder=name.rsplit("/",1)[0]
            files=[folder+"/"+base for base in ("human_label2.txt","melody.txt","finalized_chord.txt")]
            if not all(file in names for file in files):
                continue
            a,b=(annotations(z.read(file),motif_changes=motif_changes) for file in (name,files[0]))
            if a is None or b is None or a[0]!=b[0] or a[0]<8:
                continue
            bars=a[0]
            notes,chords=[],[]
            time=0
            for row in z.read(files[1]).decode().splitlines():
                if not row.strip():
                    continue
                pitch,duration=map(int,row.split())
                if pitch and duration>0:
                    notes.append((time,time+duration,pitch))
                time+=duration
            if abs(time-16*bars)>16:
                continue
            time=0
            for row in z.read(files[2]).decode().splitlines():
                match=re.search(r"\[([^\]]*)\].*\s([\d.]+)\s*$",row.strip())
                if match is None:
                    continue
                duration=round(float(match[2])*4)
                tones=[int(token) for token in re.findall(r"-?\d+",match[1]) if 0<=int(token)<12]
                chords.append((time,time+duration,tones))
                time+=duration
            if abs(time-16*bars)>16:
                continue
            target=np.zeros(bars,dtype=np.float32)
            for truth in (a[1],b[1]):
                for bar in truth:
                    target[bar]+=0.5
            target[0]=-1
            tag=folder.rsplit("/",1)[-1]
            bucket=int.from_bytes(sha256(tag.encode()).digest()[:4],"big")%10
            fold=2 if bucket<2 else 1 if bucket==2 else 0
            vector=bar_features(notes,chords,bars)
            if motif_changes:
                changes=np.zeros(bars,dtype=np.float32)
                for truth in (a[2],b[2]):
                    for bar in truth:
                        changes[bar]+=0.5
                changes[0]=-1
                splits[fold].append((vector,np.column_stack((target,changes)),a[2],b[2]))
            else:
                splits[fold].append((vector,target,a[1],b[1]))
    return splits


def batches(rows,device,shuffle=False):
    order=torch.randperm(len(rows)) if shuffle else torch.arange(len(rows))
    for ids in order.split(48):
        x,y=zip(*[(rows[i][0],rows[i][1]) for i in ids])
        x=pad_sequence([torch.from_numpy(row) for row in x],batch_first=True).to(device)
        y=pad_sequence([torch.from_numpy(row) for row in y],batch_first=True,padding_value=-1).to(device)
        yield x,y


def score(predictions,rows,tolerance):
    hits=predicted=actual=0
    for guess,(_,_,a,b) in zip(predictions,rows):
        for truth in (a,b):
            remaining=set(truth)
            for point in guess:
                candidates=[other for other in remaining if abs(point-other)<=tolerance]
                if candidates:
                    remaining.remove(min(candidates))
                    hits+=1
            predicted+=len(guess)
            actual+=len(truth)
    return {"precision":hits/max(1,predicted),"recall":hits/max(1,actual),
            "f1":2*hits/max(1,predicted+actual)}


@torch.no_grad()
def predict(model,rows,device):
    predictions=[]
    for x,_ in batches(rows,device):
        predictions.extend(model(x).sigmoid().cpu().numpy())
    return [p[:len(row[0])] for p,row in zip(predictions,rows)]


def baselines(rows):
    fixed=[list(range(4,len(row[0]),4)) for row in rows]
    novelty=[]
    for x,_,_,_ in rows:
        values=x[:,-6]
        novelty.append(peaks(values,np.quantile(values,0.76)))
    return fixed,novelty


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--epochs",type=int,default=18)
    parser.add_argument("--transpose",action="store_true")
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    train,valid,test=load(args.archive)
    if min(map(len,(train,valid,test)))<10:
        raise ValueError("Not enough aligned 4/4 phrase annotations")
    model=SectionBoundaries().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0015)
    best=None
    for epoch in range(1,args.epochs+1):
        model.train()
        for x,y in batches(train,device,True):
            if args.transpose:
                # Change pitch class consistently while leaving rhythm and the
                # already transposition-invariant distance features untouched.
                shift=int(torch.randint(0,12,()).item())
                x[..., :12]=x[..., :12].roll(shift,dims=-1)
                x[..., 28:40]=x[..., 28:40].roll(shift,dims=-1)
            mask=y>=0
            loss=binary_cross_entropy_with_logits(model(x)[mask],y[mask],pos_weight=torch.tensor(2.4,device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        probabilities=predict(model,valid,device)
        value,threshold=max((score([peaks(p,cut) for p in probabilities],valid,0)["f1"],float(cut))
                            for cut in np.arange(0.20,0.79,0.04))
        if best is None or value>best[0]:
            best=(value,epoch,threshold,deepcopy(model.state_dict()))
        print(f"epoch={epoch} validation_exact_f1={value:.4f}",flush=True)
    model.load_state_dict(best[3])
    predictions=[peaks(p,best[2]) for p in predict(model,test,device)]
    fixed,novelty=baselines(test)
    report={"songs_by_split":[len(train),len(valid),len(test)],"epoch":best[1],"threshold":best[2],
            "transposition_augmentation":args.transpose,
            "validation_exact_f1":best[0],
            "test":{name:{"exact":score(guesses,test,0),"within_one_bar":score(guesses,test,1)}
                    for name,guesses in (("learned",predictions),("four_bar_grid",fixed),("novelty",novelty))}}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({"weights":{k:v.cpu() for k,v in best[3].items()},"threshold":best[2]},args.out/"section_boundaries.pt")
    (args.out/"section_boundaries_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
