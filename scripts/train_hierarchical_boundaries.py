"""Learn changes of song motif separately from phrase boundaries."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from songgen.cover.section_boundaries import HierarchicalBoundaries, RecurrenceBoundaries, SectionBoundaries, peaks
from train_section_boundaries import batches, load, score


@torch.no_grad()
def predict_probabilities(model, rows, device):
    # Use the same unpadded input as the arrangement planner.
    probabilities = []
    for features, _, _, _ in rows:
        inputs = torch.from_numpy(features[None]).to(device)
        scores = (model.change_probability(inputs) if isinstance(model, (HierarchicalBoundaries, RecurrenceBoundaries))
                  else model(inputs).sigmoid())
        probabilities.append(scores[0].cpu().numpy())
    return probabilities


def select_threshold(probabilities, rows):
    return max((score([peaks(p,cut) for p in probabilities],rows,0)["f1"],float(cut))
               for cut in np.arange(0.16,0.79,0.035))


def evaluate(probabilities,rows,threshold):
    prediction=[peaks(p,threshold) for p in probabilities]
    return {"threshold":threshold,"exact":score(prediction,rows,0),
            "within_one_bar":score(prediction,rows,1)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","phrase_model","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    train,valid,test=load(args.archive,motif_changes=True)
    if min(map(len, (train, valid, test))) < 10:
        raise ValueError("Not enough aligned 4/4 motif annotations")
    legacy=SectionBoundaries().to(device)
    state=torch.load(args.phrase_model,map_location="cpu",weights_only=True)
    legacy.load_state_dict(state["weights"])
    legacy.eval()
    model=HierarchicalBoundaries().to(device)
    for index in (0,2):
        model.encoder[index].load_state_dict(legacy.layers[index].state_dict())
    model.phrase.load_state_dict(legacy.layers[4].state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0009)
    weights=torch.tensor([2.,3.5],device=device)
    best=None
    for epoch in range(1,31):
        model.train()
        for x,y in batches(train,device,True):
            shift=int(torch.randint(0,12,()).item())
            x[...,:12]=x[...,:12].roll(shift,dims=-1)
            x[...,28:40]=x[...,28:40].roll(shift,dims=-1)
            valid_notes=y[...,0]>=0
            logits=model(x)
            loss=binary_cross_entropy_with_logits(logits[valid_notes],y[valid_notes],pos_weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        value,threshold=select_threshold(predict_probabilities(model,valid,device),valid)
        if best is None or value>best[0]:
            best=(value,threshold,epoch,deepcopy(model.state_dict()))
        print(f"epoch={epoch} validation_change_f1={value:.4f}",flush=True)
    model.load_state_dict(best[3])
    baseline_cut=select_threshold(predict_probabilities(legacy,valid,device),valid)[1]
    report={"songs_by_split":[len(train),len(valid),len(test)],"epoch":best[2],
            "validation_exact_f1":best[0],
            "test":{"motif_change_model":evaluate(predict_probabilities(model,test,device),test,best[1]),
                    "previous_phrase_model":evaluate(predict_probabilities(legacy,test,device),test,baseline_cut)}}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({"hierarchical_weights":{k:v.cpu() for k,v in best[3].items()},"threshold":best[1]},
               args.out/"hierarchical_boundaries.pt")
    (args.out/"hierarchical_boundaries_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
