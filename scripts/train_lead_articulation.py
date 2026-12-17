"""Fit a distribution of note lengths, including full-length guitar notes."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

from mido import MidiFile
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from songgen.cover.lead_articulation import GATE_LEVELS, LeadArticulation, gate_features, gated_duration
from train_tab_performance import song_fold, tab_tracks
from train_tab_sequence import phrases


METAL_FOLDERS = {
    "Black_Sabbath", "Dream_Theater", "Iron_Maiden", "Joe_Satriani", "Judas_Priest",
    "Megadeth", "Metallica", "Ozzy_Osbourne", "Pantera", "Steve_Vai", "Slayer",
}


def metal_phrases(root):
    """Select high-register monophonic fragments from local electric-guitar parts."""
    for artist in sorted(METAL_FOLDERS):
        for path in sorted((root/artist).glob("*.mid")):
            song = f"{artist}/{re.sub(r'\.\d+$', '', path.stem.casefold())}"
            try:
                midi = MidiFile(path)
            except (OSError, ValueError, EOFError):
                continue
            if midi.ticks_per_beat <= 0:
                continue
            scale = 4/midi.ticks_per_beat
            for track in midi.tracks:
                programs = {event.channel for event in track if event.type=="program_change"
                            and 27 <= event.program <= 31}
                held, notes = {}, []
                position = 0
                for event in track:
                    position += event.time
                    if event.type not in {"note_on","note_off"} or event.channel not in programs:
                        continue
                    key=(event.channel,event.note)
                    if event.type=="note_on" and event.velocity:
                        held[key] = position*scale
                    elif key in held:
                        notes.append((held.pop(key),position*scale,event.note))
                notes.sort()
                line = []
                for i,note in enumerate(notes):
                    overlaps = ((i and note[0] < notes[i-1][1]-0.35)
                                or (i+1 < len(notes) and note[1] > notes[i+1][0]+0.35))
                    if overlaps or (line and note[0]-line[-1][1]>8) or len(line)>=20:
                        if len(line)>=4 and np.median([p for _,_,p in line])>=58 and len({p for _,_,p in line})>=3:
                            yield song,line
                        line = []
                    if not overlaps:
                        line.append(note)
                if len(line)>=4 and np.median([p for _,_,p in line])>=58 and len({p for _,_,p in line})>=3:
                    yield song,line


def collect(archive):
    data = [[], [], []]
    songs = [set(), set(), set()]
    if archive.is_dir():
        sources = metal_phrases(archive)
    else:
        sources = ((title,phrase) for title,attacks,_ in tab_tracks(archive) for phrase in phrases(attacks))
    for title, phrase in sources:
        fold = song_fold(title)
        for index, (note, next_note) in enumerate(zip(phrase, phrase[1:])):
            start, end, pitch = note[:3]
            gap = next_note[0]-start
            if not 1 <= gap <= 24 or end <= start:
                continue
            previous = phrase[index-1] if index else note
            features = gate_features(gap, start-previous[0] if index else gap, pitch-previous[2],
                                     next_note[2]-pitch, start%16, pitch)
            data[fold].append((features, min(1.0,(end-start)/gap)))
            songs[fold].add(title)
    return data, list(map(len, songs))


@torch.inference_mode()
def measure(prediction, observed):
    short = observed < 0.90
    proposed = prediction < 0.90
    correct = int((short & proposed).sum())
    return {
        "mae": float((prediction-observed).abs().mean()),
        "short_note_mae": float((prediction[short]-observed[short]).abs().mean()),
        "short_note_precision": correct/max(1,int(proposed.sum())),
        "short_note_recall": correct/max(1,int(short.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.manual_seed(95)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data, songs = collect(args.archive)
    fields = [(torch.tensor(np.asarray(x),device=device,dtype=torch.float32),
               torch.tensor(y,device=device,dtype=torch.float32)) for x,y in (zip(*fold) for fold in data)]
    (train,y),(valid,vy),(test,ty) = fields
    model=LeadArticulation().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0015)
    centers=y.new_tensor(GATE_LEVELS)
    target=abs(y[:,None]-centers).argmin(1)
    baseline=y.median()
    best=None
    counts = target.bincount(minlength=len(centers)).clamp_min(1).float()
    weights = (counts.sum()/counts).sqrt().clamp(max=8.0)
    choices = torch.arange(0.08,0.96,0.02).tolist()
    for epoch in range(1,61):
        for indices in torch.randperm(len(train),device=device).split(1024):
            loss=cross_entropy(model(train[indices]),target[indices],weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits=model(valid)
            error, negative_recall, cut = min(
                ((result["mae"], -result["short_note_recall"], cutoff)
                 for cutoff in choices for result in [measure(gated_duration(logits,cutoff),vy)]),
                key=lambda row: row[:2],
            )
            quality = (error,negative_recall)
        if best is None or quality<best[0]:
            best=(quality,epoch,deepcopy(model.state_dict()),cut)
    model.load_state_dict(best[2])
    learned=measure(gated_duration(model(test),best[3]),ty)
    fixed=measure(baseline.expand_as(ty),ty)
    report={"songs_by_split":songs,"notes_by_split":list(map(len,data)),"epoch":best[1],"threshold":best[3],
            "validation_mae":best[0][0],"validation_baseline_mae":float((baseline-vy).abs().mean()),
            "test":{"learned":learned,"training_median_baseline":fixed,
                    "full_hold_baseline":measure(torch.ones_like(ty),ty)}}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({"weights":{k:v.cpu() for k,v in best[2].items()},"threshold":best[3]},args.out/"lead_articulation.pt")
    (args.out/"lead_articulation_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
