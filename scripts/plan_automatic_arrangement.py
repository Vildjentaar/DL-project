"""Build an arrangement plan from a source analysis and learned rhythm densities."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from songgen.cover.arrangement_density import load_density,predict_song
from songgen.cover.band_cover import select_lead_key
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts


def plan(lead,energy,density,featured,returns=()):
    bars=len(energy)
    if bars<1:
        raise ValueError("Empty arrangement")
    voice=np.zeros(bars,dtype=float)
    for start,pitch,duration in lead:
        for pos in range(start,min(bars*16,start+duration)):
            if pos>=0:
                voice[pos//16]+=1/16
    singing=voice>=0.25
    relative=np.clip((energy-np.median(energy))/max(np.std(energy),0.055),-2,2)
    guitar=density[:,1]
    learned=(guitar-np.median(guitar))/max(np.std(guitar),0.75)
    momentum=np.convolve(np.pad(relative+0.50*learned,(1,1),mode="edge"),[0.25,0.5,0.25],"valid")
    high=max(0.22,np.quantile(momentum,0.61))
    modes=[("chorus" if value>=high else "verse") if singing[i] else
           ("bridge" if bars>4 else "intro") for i,value in enumerate(momentum)]
    active=np.flatnonzero(singing)
    if len(active):
        modes[:active[0]]=["intro"]*active[0]
        modes[active[-1]+1:]=["outro"]*(bars-active[-1]-1)
    for i in range(1,bars-1):
        if modes[i-1]==modes[i+1] and modes[i] in {"bridge","chorus","verse"}:
            modes[i]=modes[i-1]
    for entry in returns:
        if entry.get("variant") or "returns_to_bar" not in entry:
            continue
        anchors=tuple(bar-1 for bar in (entry["bar"],entry["returns_to_bar"]))
        if any(modes[i]=="chorus" for i in anchors):
            for anchor in anchors:
                for pos in range(max(0,anchor-2),min(bars,anchor+4)):
                    if singing[pos] and modes[pos]=="verse":
                        modes[pos]="chorus"
    for bar in featured:
        i=bar-1
        for pos in range(i,min(bars,i+4)):
            if not singing[pos]:
                modes[pos]="solo"
    for i in range(1,bars):
        if modes[i]=="chorus" and modes[i-1]=="verse":
            modes[i-1]="lift"
    strong=[i for i,mode in enumerate(modes) if mode=="chorus"]
    if strong:
        last=strong[-1]
        first=last
        while first>0 and modes[first-1]=="chorus":
            first-=1
        if first>=bars*0.67 and last-first>=1:
            modes[first:last+1]=["final"]*(last-first+1)
    sections=[]
    labels={"intro":"Giriş","verse":"Kıta","lift":"Yükseliş","chorus":"Nakarat",
            "bridge":"Ara bölüm","solo":"Gitar cevabı","final":"Final nakaratı","outro":"Kapanış"}
    for mode,entries in groupby(enumerate(modes,1),key=lambda item:item[1]):
        indices=[i for i,_ in entries]
        sections.append({"name":labels[mode],"first":indices[0],"last":indices[-1],"mode":mode})
    return sections


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","model","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--boundary-model",type=Path)
    parser.add_argument("--midi-source",type=Path)
    args=parser.parse_args()
    data=json.loads((args.source/"cover.json").read_text(encoding="utf-8"))
    path = args.midi_source or args.source/"transcription.mid"
    parts = read_parts(path.read_bytes())
    lead_key = select_lead_key(parts, None if args.midi_source is not None else 1)
    stop = 16*data["bars"]
    melody = [(p,n,min(d,stop-p)) for p,n,d in monophonic(parts[lead_key]) if p < stop]
    density=predict_song(load_density(args.model),melody,data["harmony"])
    sections=plan(melody,np.asarray(data["bar_activity"]),density,
                  data["guitar_performance"]["learned_motif_bars"],data["riff_returns"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={"sections":sections,"source_melody":melody,"density_roles":["bass","guitar","kick"],
            "attacks_per_bar":np.round(density,3).tolist()}
    if args.boundary_model is not None:
        import torch

        from songgen.cover.section_boundaries import (
            HierarchicalBoundaries, RecurrenceBoundaries, SectionBoundaries, bar_features,
            boundary_candidates, recurrence_features, refine_sections,
        )

        state=torch.load(args.boundary_model,map_location="cpu",weights_only=True)
        notes=[(onset,onset+duration,pitch) for onset,pitch,duration in melody]
        chords=[(i*8,(i+1)*8,[(row["root"]+v)%12 for v in row["intervals"]])
                for i,row in enumerate(data["harmony"])]
        x=bar_features(notes,chords,data["bars"])
        with torch.inference_mode():
            threshold = state["threshold"]
            if "recurrence_weights" in state:
                features = torch.from_numpy(np.column_stack((x, recurrence_features(x)))[None])
                scores = []
                for weights in state["recurrence_weights"]:
                    net = RecurrenceBoundaries()
                    net.load_state_dict(weights)
                    scores.append(net.eval().change_probability(features)[0].numpy())
                probabilities = np.mean(scores, axis=0)
                report["transition_candidates"] = [bar+1 for bar in boundary_candidates(probabilities, threshold)]
                report["candidate_threshold"] = threshold
                threshold = state["planning_threshold"]
                target = "motif_change"
            else:
                features = torch.from_numpy(x[None])
                hierarchical = "hierarchical_weights" in state
                net = HierarchicalBoundaries() if hierarchical else SectionBoundaries()
                net.load_state_dict(state["hierarchical_weights"] if hierarchical else state["weights"])
                net.eval()
                scores = net.change_probability(features) if hierarchical else net(features).sigmoid()
                probabilities = scores[0].numpy()
                target = "motif_change" if hierarchical else "phrase_start"
        report["before_boundary_model"]=sections
        sections=refine_sections(sections,probabilities,threshold)
        report.update(sections=sections,boundary_probabilities=probabilities.round(4).tolist(),
                      boundary_threshold=threshold,boundary_target=target)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(sections,ensure_ascii=False))


if __name__=="__main__":
    main()
