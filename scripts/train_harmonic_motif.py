"""Train chord/rhythm-conditioned motif continuation from POP909-CL."""

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from mido import MidiFile
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from songgen.cover.harmonic_motif import HarmonicMotif, conditioned_features
from songgen.cover.motif_continuation import RADIUS


def notes(track, scale):
    position = 0
    active = {}
    result = []
    for msg in track:
        position += msg.time
        if msg.type == "note_on" and msg.velocity:
            active[msg.note] = position
        elif msg.type in ("note_off","note_on") and msg.note in active:
            result.append((active.pop(msg.note)*scale,position*scale,msg.note))
    return sorted(result)


def song_examples(midi):
    tracks = {t.name.upper(): t for t in midi.tracks}
    scale = 4/midi.ticks_per_beat
    lead = notes(tracks["MELODY"],scale)
    chords = notes(tracks["CHORDS"],scale)
    active = [set() for _ in range(int(max((end for _,end,_ in lead),default=0))+2)]
    for start,end,pitch in chords:
        for pos in range(max(0,round(start)),min(len(active),round(end))):
            active[pos].add(pitch%12)
    for start in range(0,len(lead)-7,4):
        line = lead[start:start+8]
        timing = [round(row[0]) for row in line]
        pitches = [row[2] for row in line]
        if any(not 0<b-a<=12 for a,b in zip(timing,timing[1:])) or len(set(pitches[:4]))<2:
            continue
        target = np.diff(pitches)[3:]
        if any(abs(target)>RADIUS) or any(not active[t] for t in timing[4:]):
            continue
        x = np.stack([conditioned_features(pitches[:4],pitches[:4+i],i,timing[4+i],
                                           timing[3+i],active[timing[4+i]]) for i in range(4)])
        yield x,target+RADIUS


def load_data(archive,device):
    splits = [[],[],[]]
    songs = [0,0,0]
    with ZipFile(archive) as z:
        for filename in sorted(z.namelist()):
            if not filename.endswith(".mid"):
                continue
            bucket = int.from_bytes(sha256(Path(filename).stem.encode()).digest()[:4],"big")%10
            split = 2 if bucket<2 else 1 if bucket==2 else 0
            pairs = list(song_examples(MidiFile(file=BytesIO(z.read(filename)))))
            if pairs:
                splits[split].extend(pairs)
                songs[split] += 1
    return [(torch.as_tensor(np.concatenate(x),device=device),
             torch.as_tensor(np.concatenate(y),device=device,dtype=torch.long))
            for x,y in (zip(*group) for group in splits)],songs


def inputs(x, full):
    if full:
        return x
    masked = x.clone()
    masked[:,8:] = 0
    return masked


@torch.no_grad()
def measure(model,data,full):
    x,y = data
    logits = torch.cat([model(inputs(chunk,full)) for chunk in x.split(4096)])
    prediction = logits.argmax(-1)
    return {"notes":len(y),"accuracy":float((prediction==y).float().mean()),
            "mae_semitones":float((prediction-y).abs().float().mean()),
            "stationary_mae_semitones":float((RADIUS-y).abs().float().mean()),
            "cross_entropy":float(cross_entropy(logits,y))}


@torch.no_grad()
def rollout(weights,data,full):
    """Evaluate four-step free-running pitch instead of supplying true past notes."""
    x,y = data
    model = HarmonicMotif().to(x.device)
    model.load_state_dict(weights)
    model.eval()
    x = x.reshape(-1,4,23)
    truth = (y.reshape(-1,4)-RADIUS).cumsum(-1)
    true_previous = torch.cat((torch.zeros_like(truth[:,:1]),truth[:,:-1]),dim=1)
    history = torch.round(x[:,0,3:7]*12)
    origin = history[:,-1].clone()
    recent = history[:,-1].clone()
    errors = []
    for step in range(4):
        condition = x[:,step].clone()
        condition[:,3:7] = torch.clamp(history,-24,24)/12
        pitch_shift = (recent-origin-true_previous[:,step]).long()
        bins = (torch.arange(12,device=x.device)[None,:]+pitch_shift[:,None])%12
        condition[:,11:] = condition[:,11:].gather(1,bins)
        next_note = recent + model(inputs(condition,full)).argmax(-1) - RADIUS
        history = torch.cat((history[:,1:],next_note[:,None]),dim=1)
        recent = next_note
        errors.append((recent-origin-truth[:,step]).abs())
    return {"phrases":len(x),"pitch_mae_semitones":float(torch.stack(errors).mean()),
            "stationary_pitch_mae_semitones":float(truth.abs().float().mean()),
            "last_note_mae_semitones":float(errors[-1].mean())}


def fit(train,valid,test,device,full):
    torch.manual_seed(42)
    net = HarmonicMotif().to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=0.002)
    best = None
    for epoch in range(1,9):
        for idx in torch.randperm(len(train[0]),device=device).split(768):
            logits = net(inputs(train[0][idx],full))
            loss = cross_entropy(logits,train[1][idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        stats = measure(net,valid,full)
        if best is None or stats["cross_entropy"]<best[0]:
            best = stats["cross_entropy"],deepcopy(net.state_dict()),epoch
        print(f"conditioned={full} epoch={epoch} val={stats['cross_entropy']:.3f}",flush=True)
    net.load_state_dict(best[1])
    return {k:v.cpu() for k,v in best[1].items()},{"epoch":best[2],
              "validation":measure(net,valid,full),"test":measure(net,test,full),
              "free_running_test":rollout(best[1],test,full)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups,songs = load_data(args.archive,device)
    _,unconditioned = fit(*groups,device,False)
    weights,conditioned = fit(*groups,device,True)
    report = {"songs_by_split":songs,"training_notes":len(groups[0][1]),"device":device,
              "without_harmony_and_rhythm":unconditioned,"conditioned":conditioned}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({"harmonic_weights":weights},args.out/"harmonic_motif.pt")
    (args.out/"harmonic_motif_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
