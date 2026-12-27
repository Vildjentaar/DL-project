"""Place and perform a guitar solo derived from the source melody."""

import numpy as np
import torch
from torch import nn

from .joint_motif import develop
from .performance import Attack, performance_track

SOLO_BARS = 4


class SoloSustain(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())


def sustain_features(gap, prior_gap, interval, second_half, ordinal, final):
    return (min(gap, 16)/16, min(prior_gap, 16)/16, min(abs(interval), 12)/12,
            float(second_half), ordinal, float(final))


def solo_window(voice, sections, seconds, rate, ticks):
    """Prefer the quiet space between choruses, then the opening, then other gaps."""
    hop = rate//100
    frame_count = len(voice)//hop
    if not frame_count:
        return (1, 1+SOLO_BARS), "opening_extension"
    frames = voice[:frame_count*hop].reshape(frame_count, -1)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = rms >= max(0.0018, 0.16*float(np.quantile(rms, 0.97)))
    loud = np.r_[0, np.cumsum(active)]
    chorus = [s for s in sections if s["mode"] in {"chorus", "final"}]
    bars = sections[-1]["last"]
    options = []
    for first in range(1, bars-SOLO_BARS+2):
        end = first+SOLO_BARS
        left = min(len(active), int(seconds[(first-1)*4*ticks]*rate/hop))
        right = min(len(active), int(np.ceil(seconds[(end-1)*4*ticks]*rate/hop)))
        if right <= left or loud[right]-loud[left] > 0.03*(right-left):
            continue
        between = any(a["last"] < first and end <= b["first"] for a, b in zip(chorus, chorus[1:]))
        opening = sections[0]["mode"] == "intro" and end <= sections[0]["last"]+1
        priority = 2 if between else 1 if opening else 0
        options.append((priority, -(loud[right]-loud[left])/(right-left), -first))
    if options:
        priority, _, first = max(options)
        return (-first, -first+SOLO_BARS), ("between_choruses", "opening", "instrumental_gap")[2-priority]
    return (1, 1+SOLO_BARS), "opening_extension"


def mark_solo(sections, first, end):
    before = [{**s, "last": min(s["last"], first-1)} for s in sections if s["first"] < first]
    after = [{**s, "first": max(s["first"], end)} for s in sections if s["last"] >= end]
    return [*before, {"name": "Gitar solosu", "first": first, "last": end-1, "mode": "solo"}, *after]


def source_theme(melody, sections):
    for section in sections:
        if section["mode"] not in {"chorus", "final"}:
            continue
        notes = [n for n in melody if (section["first"]-1)*16 <= n[0] < section["last"]*16]
        if len(notes) >= 4:
            return notes
    return melody


def solo_line(melody, sections, harmony, first, end, model, rhythm=None):
    """State the theme, answer it, build to a higher resolution, then hold."""
    theme = source_theme(melody, sections)
    windows = [theme[i:i+4] for i in range(min(16, len(theme)-3)) if theme[i+3][0]-theme[i][0] <= 32]
    seed_notes = max(windows, key=lambda ns: len({n[1] for n in ns}), default=[])
    start, stop = (first-1)*16, (end-1)*16

    def chord_tones(position):
        chord = harmony[position//8]
        return [p for p in range(52, 76) if (p-chord["root"]) % 12 in chord["intervals"]]

    if seed_notes:
        source = [n[1] for n in seed_notes]
        source_steps = np.diff([n[0] for n in seed_notes])
        steps = [0, *np.cumsum(np.clip(source_steps, 2, 4)).tolist()]
        center = 63 - float(np.median(source))
        shift = 12*round(center/12)
        seed = [min((p for p in range(54, 71) if p%12 == note%12), key=lambda p: abs(p-note-shift))
                for note in source]
    else:
        steps = [0, 3, 8, 12]
        seed = [min(chord_tones(start+step), key=lambda p: abs(p-target))
                for step,target in zip(steps, (57, 62, 65, 63))]
    seed_times = [start+1+step for step in steps]
    # Ask the learned decoder for an answer one measure after the call. Fit
    # its onsets inside that measure and leave a breath before the climb.
    answer = develop(model, seed, seed_times, start+34, harmony) if model is not None else []
    times = [start+step for step in (16, 20, 23, 27)]
    if answer:
        model_times, pitches = zip(*answer)
        duration = max(1, model_times[-1]-model_times[0])
        times = [start+16+round(11*(time-model_times[0])/duration) for time in model_times]
        for i in range(1,len(times)):
            times[i] = max(times[i],times[i-1]+2)
    else:
        pitches = seed[1:]+seed[:1]
    answer = [(pos, pitch if i in (1,2) else min(chord_tones(pos), key=lambda p: abs(p-pitch)))
              for i,(pos,pitch) in enumerate(zip(times,pitches))]

    chord_counts = np.zeros(12)
    for chord in harmony[start//8:stop//8]:
        for offset in chord["intervals"]:
            chord_counts[(chord["root"]+offset)%12] += 1
    major = np.array([0,2,4,5,7,9,11])
    scale = max(((major+root)%12 for root in range(12)),key=lambda pcs: chord_counts[pcs].sum())
    # End with a chord tone that can ring through the remaining harmony.
    landing = start+48
    common = set(chord_tones(landing)) & set(chord_tones(stop-1))
    if not common:
        landing = stop-8
        common = set(chord_tones(landing))
    resolved = min(common, key=lambda p: (abs(p-73), -p))
    ascent_steps = (0,3,5,7,9,10,12,14) if landing == start+48 else (0,3,5,7,9,11,14,16,19,21)
    def choose_climb(steps):
        notes = []
        previous = answer[-1][1]
        bottom = max(previous,61)
        for i,step in enumerate(steps):
            position = start+32+step
            target = round(np.interp(i,[0,len(steps)-1],[bottom,resolved-2]))
            chord = chord_tones(position)
            choices = [p for p in range(57,min(75,resolved)) if p%12 in scale or p in chord]
            pitch = min(choices or chord, key=lambda p: abs(p-target)+0.40*abs(p-previous)
                        + 2.15*(p==previous)+0.85*(step%4==0 and p not in chord))
            notes.append((position,pitch))
            previous = pitch
        return notes

    call_and_answer = list(zip(seed_times,seed))+answer
    climb = choose_climb(ascent_steps)
    if rhythm is not None:
        from .lead_rhythm import run_steps

        timing = run_steps(rhythm,[pos for pos,_ in call_and_answer],
                           [pitch for _,pitch in call_and_answer+climb],start+32,landing,ascent_steps)
        climb = choose_climb(timing)
    return call_and_answer+climb+[(landing,resolved)]


def solo_track(line, end, ticks, total_ticks, sustain=None, vibrato=None, articulation=None):
    finish = (end-1)*16-1
    gaps = np.diff([pos for pos, _ in line]+[finish])
    data = [sustain_features(gap, gaps[i-1] if i else gap, pitch-line[i-1][1] if i else 0,
                             pos%16 >= 8, i/max(1, len(line)-1), i==len(line)-1)
            for i, ((pos,pitch), gap) in enumerate(zip(line, gaps))]
    if articulation is not None:
        from .lead_articulation import gate_features, gated_duration

        model, threshold = articulation
        features = [gate_features(gap, gaps[i-1] if i else gap,
                                 pitch-line[i-1][1] if i else 0,
                                 line[min(i+1,len(line)-1)][1]-pitch, pos%16, pitch)
                    for i,((pos,pitch),gap) in enumerate(zip(line,gaps))]
        with torch.inference_mode():
            ratios = gated_duration(model(torch.tensor(features,dtype=torch.float32)),threshold).numpy()
    elif sustain is not None:
        with torch.inference_mode():
            ratios = sustain(torch.tensor(data, dtype=torch.float32)).flatten().numpy()
    else:
        ratios = np.ones(len(line))
    # Use a comfortable compact fretting position and express same-string moves.
    strings = (40, 45, 50, 55, 59, 64)
    last_string, last_fret = 3, 5
    notes, curves = [], {}
    for i, ((pos, pitch), gap) in enumerate(zip(line, gaps)):
        string, fret = min(((j, pitch-root) for j,root in enumerate(strings) if 2 <= pitch-root <= 17),
                           key=lambda pair: abs(pair[1]-last_fret) + 1.7*abs(pair[0]-last_string))
        final = i == len(line)-1
        hold = gap if final else float(np.clip(ratios[i], 0.48, 1.0))*gap
        if i in (3,7) and gap >= 4:
            hold = min(hold, gap-1.4)
        # Millisecond-scale pick placement keeps the attacks close to the beat
        # without a sequence of equally spaced, equally loud synth strikes.
        lag = (0, 5, -2, 2, 0, 8, -1, 3)[i%8]*ticks/480
        attack = round(pos*ticks/4+lag)
        stop = max(attack+1,round((pos+hold)*ticks/4))
        velocity = 91 + (9 if i in (0,4,8) else 0) + (6 if final else 0) - 5*(pos%2)
        notes.append(Attack(attack,stop,pitch,velocity,string))
        if final or (i == 7 and gap >= 5):
            rise = min(int(ticks*0.60), (stop-attack)//2)
            points = [(attack,-7850 if final else -3900)]
            for f in np.linspace(0.17,1,7):
                points.append((attack+round(f*rise),round(points[0][1]*(1-f)**2)))
            if final:
                rate = (vibrato or {}).get("vibrato_cycles",3.4)
                depth = max(740,(vibrato or {}).get("vibrato_depth",0))
                for tick in range(attack+rise+ticks//3,stop,max(1,ticks//32)):
                    phase = (tick-attack-rise-ticks//3)/ticks
                    points.append((tick,round(depth*min(1,4*phase)*np.sin(phase*2*np.pi*rate))))
            curves[attack] = points+[(stop,0)]
        last_string, last_fret = string, fret
    return performance_track("guitar_feature", 10, 30, 66, notes, total_ticks, expression_ticks=ticks,
                             pitch_curves=curves, **(vibrato or {}))
