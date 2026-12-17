"""Train onset spacing and pitch on the same independently chord-labelled events."""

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

from songgen.cover.harmonic_motif import conditioned_features
from songgen.cover.joint_motif import JointMotif,MAX_GAP,timing_features
from songgen.cover.motif_continuation import RADIUS
from train_harmonic_motif import notes


def examples(midi):
    parts = {t.name.upper():t for t in midi.tracks}
    scale = 4/midi.ticks_per_beat
    lead = notes(parts["MELODY"], scale)
    chords = notes(parts["CHORDS"], scale)
    end = max((round(row[1]) for row in lead),default=0)
    active = np.zeros((end+50,12),dtype=bool)
    for start,stop,pitch in chords:
        active[round(start):round(stop),pitch%12] = True
    for start in range(0,len(lead)-7,4):
        line = lead[start:start+8]
        times = [round(note[0]) for note in line]
        pitch = [note[2] for note in line]
        gaps = np.diff(times)
        delta = np.diff(pitch)
        if any(gaps<=0) or any(gaps>MAX_GAP) or any(abs(delta[3:])>RADIUS) or len(set(pitch[:4]))<2:
            continue
        if not active[times[4:]].any(axis=1).all():
            continue
        timing,tonal = [],[]
        for i in range(4):
            current = times[3+i]
            change = next((g for g in range(1,MAX_GAP+1)
                           if not np.array_equal(active[current],active[current+g])),MAX_GAP)
            timing.append(timing_features(pitch[:4],pitch[:4+i],times[:4+i],i,change))
            tonal.append(conditioned_features(pitch[:4],pitch[:4+i],i,times[4+i],current,
                                               np.flatnonzero(active[times[4+i]])))
        yield (np.stack(timing),np.stack(tonal),gaps[3:]-1,delta[3:]+RADIUS,
               np.asarray(times)-times[3],np.asarray(pitch)-pitch[3],
               active[times[3]:times[3]+49],times[3]%16,pitch[3]%12)


def dataset(path,device):
    groups = [[],[],[]]
    songs = [0,0,0]
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".mid"):
                continue
            value = int.from_bytes(sha256(Path(name).stem.encode()).digest()[:4],"big")%10
            fold = 2 if value<2 else 1 if value==2 else 0
            group = list(examples(MidiFile(file=BytesIO(archive.read(name)))))
            if group:
                groups[fold].extend(group)
                songs[fold]+=1
    return [tuple(torch.as_tensor(np.stack(field),device=device) for field in zip(*group))
            for group in groups],songs


@torch.no_grad()
def single_step(model,data):
    timing,tonal,gaps,pitch,*_ = data
    g,d = model(timing,tonal)
    g,d = g.flatten(0,1),d.flatten(0,1)
    return {"gap_accuracy":float((g.argmax(-1)==gaps.flatten()).float().mean()),
            "pitch_accuracy":float((d.argmax(-1)==pitch.flatten()).float().mean()),
            "loss":float(cross_entropy(g,gaps.flatten())+cross_entropy(d,pitch.flatten()))}


@torch.no_grad()
def rollout(model,data,policy="mode"):
    *_,times,pitches,chords,phase,tonic = data
    n = len(times)
    steps = torch.arange(n,device=times.device)
    ar = torch.arange(12,device=times.device)
    past_t,past_p = times[:,:4].clone(),pitches[:,:4].clone()
    seed = past_p.clone()
    repeated = torch.diff(past_t,dim=1)
    repeat_onsets = repeated[:,[0,1,2,0]].cumsum(1)
    observed_t,observed_p = [],[]
    for i in range(4):
        current = past_t[:,-1]
        theta = (current+phase)%16*2*torch.pi/16
        current_chord = chords[steps,current]
        future = chords[steps[:,None],(current[:,None]+ar+1).clamp_max(48)]
        changes = (future!=current_chord[:,None,:]).any(-1)
        change = torch.where(changes.any(1),changes.int().argmax(1)+1,12)
        base = torch.cat((torch.diff(seed,dim=1).clamp(-12,12)/12,
                          (past_p[:,-4:]-seed[:,:1]).clamp(-24,24)/12,
                          torch.full((n,1),i/3,device=times.device)),dim=1)
        timing = torch.cat((base,repeated/12,torch.diff(past_t,dim=1)[:,-3:]/12,
                            torch.stack((theta.sin(),theta.cos(),change/12),dim=1)),dim=1)
        gap = model.onset(timing).argmax(-1)+1
        pos = current+gap
        chord = chords[steps,pos]
        pc = (past_p[:,-1]+tonic).long()
        mask = chord.gather(1,(ar[None,:]+pc[:,None])%12)
        angle = (pos+phase)%16*2*torch.pi/16
        tonal = torch.cat((base,torch.stack((gap/8,angle.sin(),angle.cos()),dim=1),mask),dim=1)
        logits = model.pitch(tonal)
        choice = logits.argmax(-1) if policy=="mode" else (
            logits.softmax(-1).cumsum(-1)<0.5).sum(-1)
        pitch = past_p[:,-1]+choice-RADIUS
        past_t = torch.cat((past_t,pos[:,None]),dim=1)
        past_p = torch.cat((past_p,pitch[:,None]),dim=1)
        observed_t.append(pos)
        observed_p.append(pitch)
    onset = torch.stack(observed_t,dim=1)
    pitch = torch.stack(observed_p,dim=1)
    return {"phrases":n,"onset_mae_steps":float((onset-times[:,4:]).abs().float().mean()),
            "repeat_seed_rhythm_mae_steps":float((repeat_onsets-times[:,4:]).abs().float().mean()),
            "pitch_mae_semitones":float((pitch-pitches[:,4:]).abs().float().mean()),
            "stationary_pitch_mae":float(pitches[:,4:].abs().float().mean())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("pitch_checkpoint",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device="cuda" if torch.cuda.is_available() else "cpu"
    (train,valid,test),songs=dataset(args.archive,device)
    model=JointMotif().to(device)
    model.pitch.load_state_dict(torch.load(args.pitch_checkpoint,weights_only=True)["harmonic_weights"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0018)
    best=None
    for epoch in range(1,9):
        model.train()
        for indices in torch.randperm(len(train[0]),device=device).split(256):
            t,h,g,p=(field[indices] for field in train[:4])
            gl,pl=model(t,h)
            loss=cross_entropy(gl.flatten(0,1),g.flatten())+cross_entropy(pl.flatten(0,1),p.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        metric=single_step(model,valid)
        if best is None or metric["loss"]<best[0]:
            best=metric["loss"],epoch,deepcopy(model.state_dict())
        print(f"epoch={epoch} validation={metric}",flush=True)
    model.load_state_dict(best[2])
    policy = min(("mode","median"),key=lambda key:rollout(model,valid,key)["pitch_mae_semitones"])
    report={"songs_by_split":songs,"training_phrases":len(train[0]),"epoch":best[1],
            "pitch_policy":policy,"single_step_test":single_step(model,test),
            "rollout_test":rollout(model,test,policy),"mode_rollout_test":rollout(model,test)}
    args.out.mkdir(parents=True,exist_ok=True)
    torch.save({"joint_weights":{k:v.cpu() for k,v in best[2].items()},"pitch_policy":policy},
               args.out/"joint_motif.pt")
    (args.out/"joint_motif_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
