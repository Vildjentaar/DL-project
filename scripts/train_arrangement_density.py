"""Learn per-bar rhythm-section activity from aligned GigaMIDI instruments."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from songgen.cover.arrangement_density import ArrangementDensity, arrangement_features


def read(path,split=None):
    with np.load(path) as z:
        styles=z["style"]
        keep=styles>0
        if split is not None:
            keep &= z["split"]==split
        melody,chords,style,groove=z["x"][keep],z["chord"][keep],styles[keep],z["groove"][keep]
        wanted=groove[:,:,[0,1,2]]
        observed=(wanted>=0).all(-1)
        target=wanted.clip(0,1).mean(-1)
        return arrangement_features(melody,chords,style),target,observed,style


def to_device(data,device):
    return tuple(torch.as_tensor(item,device=device) for item in data)


def loss(model, data):
    x,y,observed,_=data
    return binary_cross_entropy_with_logits(model(x)[observed],y[observed])


@torch.no_grad()
def evaluate(model,data,means,phase_means):
    x,target,observed,styles=data
    predictions=torch.cat([model(batch).sigmoid() for batch in x.split(512)])
    constant=means[styles.long()]
    phase=phase_means[styles.long()]
    rows={}
    for label,style in (("rock",1),("metal",2)):
        use=observed & (styles==style)[:,None,None]
        roles={}
        for i,role in enumerate(("bass","guitar","kick")):
            good=use[...,i]
            y=target[...,i][good]
            learned=predictions[...,i][good]
            typical=constant.expand_as(target)[...,i][good]
            per_position=phase[...,i][good]
            roles[role]={"model_mae_attacks_per_half_bar":float((y-learned).abs().mean()*8),
                         "style_mean_mae":float((y-typical).abs().mean()*8),
                         "phrase_position_baseline_mae":float((y-per_position).abs().mean()*8)}
        rows[label]={"windows":int((styles==style).sum()),"roles":roles}
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("controlled","broad","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    train_parts=[read(args.controlled,0)]
    train_parts.extend(read(path) for path in sorted(args.broad.glob("v2_train_*.npz")))
    training=to_device(tuple(np.concatenate(group) for group in zip(*train_parts)),device)
    validation,test=(to_device(read(args.controlled,split),device) for split in (1,2))
    x,y,known,style=training
    means=torch.zeros((3,1,3),device=device)
    phase=torch.zeros((3,y.shape[1],3),device=device)
    for tag in (1,2):
        mask=known & (style==tag)[:,None,None]
        means[tag,0]=(y*mask).sum((0,1))/mask.sum((0,1)).clamp_min(1)
        phase[tag]=(y*mask).sum(0)/mask.sum(0).clamp_min(1)
    opt_model=ArrangementDensity().to(device)
    optimizer=torch.optim.AdamW(opt_model.parameters(),lr=0.0018)
    pools=[(style==tag).nonzero().flatten() for tag in (1,2)]
    best=None
    for epoch in range(1,13):
        opt_model.train()
        size=max(len(pool) for pool in pools)
        selected=torch.stack([pool[torch.randint(len(pool),(size,),device=device)] for pool in pools]).flatten()
        for idx in selected.split(320):
            optimizer.zero_grad(set_to_none=True)
            error=loss(opt_model,tuple(item[idx] for item in training))
            error.backward()
            optimizer.step()
        opt_model.eval()
        with torch.no_grad():
            score=float(loss(opt_model,validation))
        if best is None or score<best[0]:
            best=(score,epoch,deepcopy(opt_model.state_dict()))
        print(f"epoch={epoch} validation_bce={score:.4f}",flush=True)
    opt_model.load_state_dict(best[2])
    report={"training_windows":len(x),"training_metal_windows":int((style==2).sum()),"epoch":best[1],
            "validation":evaluate(opt_model,validation,means,phase),"test":evaluate(opt_model,test,means,phase)}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.cpu() for k,v in best[2].items()},args.out/"arrangement_density.pt")
    (args.out/"arrangement_density_evaluation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
