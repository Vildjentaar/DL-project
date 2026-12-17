"""Orchestrate section roles around an existing transcription and vocal stem."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from mido import MetaMessage, MidiFile, tick2second
import numpy as np
import soundfile as sf

from songgen.cover.performance import Attack, midi_tick_seconds, performance_track, render_mix


MODES = {"intro","verse","lift","chorus","bridge","solo","final","outro"}
MIX = {
    "intro":   (0, -16, -12, -1, -60),
    "verse":   (0, -2, -1, -1, -60),
    "lift":    (0,  0,  0,  0, -60),
    "chorus":  (0,  0,  0,  0, -60),
    "bridge":  (0, -1, -2, -2,  0),
    "solo":    (0,  4,  2,  3,  4),
    "final":   (0,  0,  0,  1, -60),
    "outro":   (0, -4, -3, -2, -60),
}

SOLO_KICKS = ((0,6,8,11,14),(0,3,6,8,10,14),(0,2,3,6,8,10,11,14),(0,4,7,8,10,12,14,15))
SOLO_GUITARS = ((0,3,6,8,11,14),(0,4,6,8,10,14),(0,2,4,6,8,10,12,14),(0,4,7,8,12))


def validate(sections,bars):
    current=1
    for section in sections:
        if section["first"]!=current or section["last"]<current or section["mode"] not in MODES:
            raise ValueError("Arrangement needs contiguous, recognised sections")
        current=section["last"]+1
    if current!=bars+1:
        raise ValueError(f"Arrangement must cover all {bars} bars")


def chord_end(harmony, position, stop):
    chord=harmony[position//8]
    for boundary in range((position//8+1)*8,stop,8):
        if harmony[boundary//8]!=chord:
            return boundary
    return stop


def orchestrate(source,sections,harmony,bars,guitar_density=None):
    t=source.ticks_per_beat
    limit=bars*4*t
    lanes=defaultdict(list)
    def play(name,pos,end,pitch,velocity,delay=0):
        start=round(pos*t/4)+delay
        stop=min(limit,round(end*t/4))
        if start<stop:
            lanes[name].append(Attack(start,stop,pitch,velocity))

    for section in sections:
        mode=section["mode"]
        for bar in range(section["first"]-1,section["last"]):
            rel=bar-section["first"]+1
            start=16*bar
            tail=bar==section["last"]-1
            solo_stage=min(rel,3)
            ending=mode=="outro" and tail
            clean=mode in {"intro","verse","bridge","outro"}
            if clean and not ending:
                for j, step in enumerate((0,3,6,8,11,14) if mode=="intro" else (0,6,10,14)):
                    chord=harmony[(start+step)//8]
                    tones=chord["intervals"]
                    root=55+(chord["root"]-55)%12
                    tone=root+tones[j%len(tones)]
                    play("guitar_arpeggio",start+step,chord_end(harmony,start+step,min(start+step+5,start+16)),
                         tone,67+(6 if step in (0,8) else 0))

            if mode=="verse":
                strikes=(0,3,6,8,11,14) if rel%2==0 else (0,4,6,8,12)
            elif mode=="lift":
                strikes=(0,2,4,6,8,10,12,14)
            elif mode in {"chorus","final"}:
                strikes=(0,6,8,12) if rel%2==0 else (0,4,8,14)
            elif mode=="solo":
                strikes=SOLO_GUITARS[solo_stage]
            elif mode=="bridge":
                strikes=(0,8)
            elif mode=="outro":
                strikes=(0,)
            else:
                strikes=()
            if guitar_density is not None and mode in {"verse","lift","chorus","final"}:
                # Keep the recognisable accents while varying the number of attacks.
                target=int(np.clip(round(guitar_density[bar]),max(2,len(strikes)-1),len(strikes)+2))
                anchors=(0,8)
                preferred=list(anchors)+[step for step in strikes if step not in anchors]
                preferred.extend(step for step in (4,12,6,14,2,10) if step not in preferred)
                strikes=sorted(preferred[:target])
            for index,step in enumerate(strikes):
                pos=start+step
                chord=harmony[(start-1)//8] if ending and start else harmony[pos//8]
                root=38+(chord["root"]-38)%12
                short=mode=="verse" or (mode=="lift" and step%8!=0)
                if mode=="solo":
                    short=solo_stage<3 and step%4!=0
                end=pos+(2 if short and mode=="solo" else 1 if short else 8)
                if index+1<len(strikes):
                    end=min(end,start+strikes[index+1])
                end=chord_end(harmony,pos,min(start+16,end))
                fifth=7 if 7 in chord["intervals"] else 6 if 6 in chord["intervals"] else None
                voicing=[root] if short else ([root,root+fifth,root+12] if fifth else [root,root+12])
                velocity=84+(8 if step in (0,8) else 0)+(4 if mode in {"final","solo"} else 0)
                for i,pitch in enumerate(voicing):
                    for side in ("L","R"):
                        delay=i*(t//110) if side=="L" else (len(voicing)-1-i)*(t//95)+t//95
                        play(f"guitar_{'muted' if short else 'open'}_{side}",pos,end,pitch,
                             velocity-i*4-(4 if side=="R" else 0),delay)

            kick = ((0,6,8,10,14) if rel%2==0 else (0,4,8,11,14)) if mode in {"chorus","final"} else (
                   (0,4,6,8,10,14) if mode=="lift" else (0,6,8,14) if mode=="verse" else
                   SOLO_KICKS[solo_stage] if mode=="solo" else (0,8) if mode=="bridge" else (0,) if mode=="outro" else ())
            snare=(4,12) if mode in {"verse","chorus","final","lift","solo"} else (8,) if mode=="bridge" else ()
            hats=range(0,16,2) if mode in {"verse","lift","chorus","final","solo"} else (4,12) if mode=="bridge" else ()
            for step in kick:
                play("drums",start+step,start+step+0.45,36,104 if step%4==0 else 92)
            for step in snare:
                play("drums",start+step,start+step+0.5,38,108 if mode in {"chorus","final","solo"} else 95)
            for step in hats:
                ride=mode in {"chorus","final","solo"} and step%4==0
                play("drums",start+step,start+step+0.45,51 if ride else 42,74 if step%4==0 else 54)
            if rel==0 and mode in {"chorus","final","solo"}:
                play("drums",start,start+2,49,105)
            if mode=="solo" and solo_stage==3:
                play("drums",start,start+3,49,111)
            if tail and mode in {"lift","solo","chorus"}:
                for step,drum,velocity in ((11,50,75),(13,47,87),(14,45,94),(15,43,102)):
                    play("drums",start+step,start+step+0.6,drum,velocity)
            bass_steps=sorted(set(kick)|({0,8} if mode not in {"intro","outro"} else set()))
            for index,step in enumerate(bass_steps):
                pos=start+step
                source_bass=(harmony[(start-1)//8] if ending and start else harmony[pos//8])["bass"]
                pitch=28+(source_bass-28)%12
                end=start+(bass_steps[index+1] if index+1<len(bass_steps) else 16)
                play("bass",pos,chord_end(harmony,pos,end),pitch,92 if step%4==0 else 81)
    source.tracks=[t for t in source.tracks if t.name=="lead" or t.name=="guitar_feature" or t is source.tracks[0]]
    spec={"guitar_arpeggio":(8,27,54),"guitar_open_L":(1,30,19),"guitar_open_R":(4,30,108),
          "guitar_muted_L":(5,28,30),"guitar_muted_R":(6,28,97),"bass":(0,33,64),"drums":(9,0,64)}
    for name,(channel,program,pan) in spec.items():
        if lanes[name]:
            source.tracks.append(performance_track(name,channel,program,pan,lanes[name],limit))
    del source.merged_track
    return {name:len(events) for name,events in lanes.items()}


def prepend_intro(midi, voice, rate, bars):
    ticks = bars*4*midi.ticks_per_beat
    tempo = 500000
    for event in midi.merged_track:
        if event.time:
            break
        if event.type == "set_tempo":
            tempo = event.tempo
    for track in midi.tracks:
        if track:
            track[0] = track[0].copy(time=track[0].time+ticks)
    midi.tracks[0].insert(0, MetaMessage("set_tempo", tempo=tempo))
    del midi.merged_track
    silence = round(tick2second(ticks, midi.ticks_per_beat, tempo)*rate)
    return np.concatenate((np.zeros_like(voice, shape=(silence, voice.shape[1])), voice))


def add_solo(args, midi, voice, rate, sections, harmony, bars, density, melody):
    import torch

    from songgen.cover.band_cover import select_lead_key
    from songgen.cover.band_plan import monophonic
    from songgen.cover.pilot_data import read_parts
    from songgen.cover.lead_articulation import LeadArticulation
    from songgen.cover.lead_rhythm import LeadRhythm
    from songgen.cover.solo import SOLO_BARS, SoloSustain, mark_solo, solo_line, solo_track, solo_window

    if melody is None:
        parts = read_parts((args.source/"transcription.mid").read_bytes())
        melody = monophonic(parts[select_lead_key(parts, 1)])
    sections = [{**s, "name": "Ara bölüm", "mode": "bridge"} if s["mode"] == "solo" else s for s in sections]
    seconds = midi_tick_seconds(midi)
    if voice is None:
        # The source MIDI lead provides a timing mask when there is no vocal stem.
        voice = np.zeros((round(seconds[-1]*rate)+1, 1), dtype=np.float32)
        for onset, _, duration in melody:
            left = round(onset*midi.ticks_per_beat/4)
            right = min(len(seconds)-1, round((onset+duration)*midi.ticks_per_beat/4))
            if left < right:
                voice[round(seconds[left]*rate):round(seconds[right]*rate)] = 0.1
    (first, end), placement = solo_window(voice, sections, seconds, rate, midi.ticks_per_beat)
    if placement == "opening_extension":
        voice = prepend_intro(midi, voice, rate, SOLO_BARS)
        seed = harmony[:SOLO_BARS*2]
        harmony = [seed[i%len(seed)] for i in range(SOLO_BARS*2)] + harmony
        sections = [{**s, "first": s["first"]+SOLO_BARS, "last": s["last"]+SOLO_BARS} for s in sections]
        melody = [(start+SOLO_BARS*16,pitch,duration) for start,pitch,duration in melody]
        if density is not None:
            density = np.pad(density, (SOLO_BARS, 0), mode="edge")
        bars += SOLO_BARS
    phrase_model = torch.load(args.solo_model, map_location="cpu", weights_only=True)
    rhythm = None
    if args.lead_rhythm:
        rhythm = LeadRhythm()
        rhythm.load_state_dict(torch.load(args.lead_rhythm, map_location="cpu", weights_only=True))
        rhythm.eval()
    line = solo_line(melody, sections, harmony, first, end, phrase_model, rhythm)
    sustain = None
    if args.solo_sustain:
        sustain = SoloSustain()
        sustain.load_state_dict(torch.load(args.solo_sustain, map_location="cpu", weights_only=True))
        sustain.eval()
    articulation = None
    if args.lead_articulation:
        checkpoint = torch.load(args.lead_articulation, map_location="cpu", weights_only=True)
        model = LeadArticulation()
        model.load_state_dict(checkpoint["weights"])
        articulation = (model.eval(),checkpoint["threshold"])
    vibrato = {}
    if args.solo_vibrato:
        profile = json.loads(args.solo_vibrato.read_text(encoding="utf-8"))
        if profile["enabled"][0]:
            seconds = midi_tick_seconds(midi)
            tick = (first-1)*4*midi.ticks_per_beat
            beat = seconds[tick+midi.ticks_per_beat]-seconds[tick]
            vibrato["vibrato_cycles"] = profile["rate_hz"]*beat
        if profile["enabled"][1]:
            vibrato["vibrato_depth"] = profile["depth_cents"]*8192/200
    ticks = midi.ticks_per_beat
    midi.tracks = [track for track in midi.tracks if track.name != "guitar_feature"]
    midi.tracks.append(solo_track(line, end, ticks, bars*4*ticks, sustain, vibrato, articulation))
    details = {"first": first, "last": end-1, "placement": placement, "pitches": [pitch for _,pitch in line],
               "sixteenth_note_positions": [position for position,_ in line],
               "recorded_guitar": args.lead_bank is not None,
               "learned_articulation": articulation is not None, "learned_rhythm": rhythm is not None}
    return voice, mark_solo(sections, first, end), harmony, bars, density, details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","plan","output"):
        parser.add_argument(name,type=Path)
    for name in ("synth","font","guitar","clean","drums","mute"):
        parser.add_argument(name,type=Path,nargs="?",default=Path("-"))
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--solo-model", type=Path)
    parser.add_argument("--solo-sustain", type=Path)
    parser.add_argument("--solo-vibrato", type=Path)
    parser.add_argument("--lead-bank", type=Path)
    parser.add_argument("--lead-articulation", type=Path)
    parser.add_argument("--lead-rhythm", type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    previous=json.loads((args.source/"cover.json").read_text(encoding="utf-8"))
    plan=json.loads(args.plan.read_text(encoding="utf-8"))
    sections=plan if isinstance(plan,list) else plan["sections"]
    validate(sections,previous["bars"])
    midi=MidiFile(args.source/"cover.mid")
    density=None
    if isinstance(plan,dict):
        density=np.asarray(plan["attacks_per_bar"])[:,plan["density_roles"].index("guitar")]
        if density.shape!=(previous["bars"],) or not np.isfinite(density).all():
            raise ValueError("Guitar density must provide a finite value for each bar")
    voice,rate=None,44100
    if not args.midi_only:
        if args.synth == Path("-") or args.font == Path("-"):
            parser.error("Audio rendering requires synth and font paths")
        voice,rate=sf.read(args.source/"lead.wav",dtype="float32",always_2d=True)
        if rate!=44100:
            raise ValueError("Lead stem must be 44.1 kHz")
        if voice.shape[1] == 1:
            voice = np.repeat(voice, 2, axis=1)
    harmony, bars = previous["harmony"], previous["bars"]
    solo = None
    if args.solo_model is not None:
        melody = plan.get("source_melody") if isinstance(plan, dict) else None
        voice, sections, harmony, bars, density, solo = add_solo(
            args,midi,voice,rate,sections,harmony,bars,density,melody,
        )
    validate(sections, bars)
    counts=orchestrate(midi,sections,harmony,bars,density)
    seconds=midi_tick_seconds(midi)
    midi_path=args.output/"cover.mid"
    midi.save(midi_path)
    sections_with_time=[]
    for section in sections:
        tick=(section["first"]-1)*4*midi.ticks_per_beat
        sections_with_time.append({**section,"seconds":float(seconds[tick])})
    metadata = {"sections": sections_with_time, "note_counts": counts, "solo": solo}
    if args.midi_only:
        (args.output/"arrangement.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        return
    banks={name: path for name,path in (("guitar",args.guitar),("clean",args.clean),("drums",args.drums))
           if path != Path("-")}
    report=render_mix(midi_path,args.output,args.synth,args.font,lead_audio=voice,
                      banks=banks,mute_bank=args.mute if args.mute != Path("-") else None,
                      lead_bank=args.lead_bank if solo else None)
    stems=report["stems"]
    data={name:sf.read(args.output/f"{name}.wav",dtype="float32")[0] for name in stems}
    for i,name in enumerate(("lead","drums","bass","guitars","lead_guitar")):
        if name not in data or name=="lead":
            continue
        amp=np.ones(len(data[name]),dtype=np.float32)
        for j,section in enumerate(sections_with_time):
            current=MIX[section["mode"]][i]
            former=MIX[sections[j-1]["mode"]][i] if j else current
            left=round(section["seconds"]*rate)
            right=round(sections_with_time[j+1]["seconds"]*rate) if j+1<len(sections) else len(amp)
            # Smooth gain changes, particularly when the lead-guitar role changes.
            width=min(right-left,round(rate*0.14))
            amp[left:left+width]=10**(np.linspace(former,current,width)/20)
            amp[left+width:right]=10**(current/20)
        data[name]*=amp[:,None]
    mix=sum(data.values())
    scale=min(1,0.96/max(float(np.max(np.abs(mix))),1e-7))
    if not np.isfinite(mix).all():
        raise ValueError("Arrangement mix is not finite")
    for name,samples in data.items():
        sf.write(args.output/f"{name}.wav",samples*scale,rate,subtype="PCM_24")
    sf.write(args.output/"cover.wav",mix*scale,rate,subtype="PCM_24")
    (args.output/"arrangement.json").write_text(json.dumps({"sections":sections_with_time,"note_counts":counts,
        "solo":solo,"peak":float(np.max(np.abs(mix))*scale),"sample_rate":rate},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"{len(sections)} sections, {sum(counts.values())} arranged backing notes")


if __name__=="__main__":
    main()
