"""Carry a recognizable vocal-derived guitar motif through related sections."""

import numpy as np


def source_motif(melody, start):
    local = [(onset-start, pitch, duration) for onset, pitch, duration in melody
             if start-16 <= onset < start+32]
    if sum(1 for pitch in {note[1] % 12 for note in local if note[0] >= 0}) >= 4:
        local = [note for note in local if note[0] >= 0]
    if not local:
        return []
    origin = min(0, min(note[0] for note in local))
    span = 32-origin
    cells = {}
    for onset, pitch, duration in local:
        position = (onset-origin)*32//span
        cell = position//4
        if cell not in cells or duration > cells[cell][2]:
            cells[cell] = (position, pitch, duration)
    motif = []
    for position, pitch, duration in (cells[key] for key in sorted(cells)):
        if motif:
            previous = motif[-1][1]
            # An isolated vocal octave flip should not become a guitar string jump.
            pitch = min((pitch-12, pitch, pitch+12), key=lambda note: abs(note-previous))
        if not motif or pitch != motif[-1][1]:
            motif.append((position, pitch, duration))
    return motif


def phrase_pitches(motif, positions, harmony, transpose, instrumental):
    source = np.array([note[1] for note in motif])
    center = 70 if instrumental else 58
    octave = round((58-float(np.median(source))-transpose)/12)*12
    if instrumental:
        octave += 12
    desired = source + octave + transpose
    pitches = np.arange(center-9, center+13)
    costs = []
    for index, position in enumerate(positions):
        chord = harmony[position//8]
        tones = {(chord["root"]+offset) % 12 for offset in chord["intervals"]}
        resolution = position % 8 == 0 or index == len(positions)-1
        costs.append(np.abs(pitches-desired[index])*0.54 +
                     np.array([0.0 if pitch % 12 in tones else (3.3 if resolution else 1.0)
                               for pitch in pitches]))
    running = costs[0]
    path = []
    jumps = pitches[None, :] - pitches[:, None]
    for index, target in enumerate(costs[1:], 1):
        source_jump = int(np.clip(desired[index]-desired[index-1], -12, 12))
        move_cost = 0.27*np.abs(jumps-source_jump) + 0.35*np.maximum(0, np.abs(jumps)-7)
        candidates = running[:, None] + move_cost
        best = candidates.argmin(axis=0)
        path.append(best)
        running = target + candidates[best, np.arange(len(pitches))]
    last = int(running.argmin())
    result = [int(pitches[last])]
    for previous in reversed(path):
        last = int(previous[last])
        result.append(int(pitches[last]))
    return result[::-1]


def riff_hook_phrases(melody, harmony, returns, *, continuation=None, rests=()):
    learned = [entry for entry in returns if "riff_attack_steps" in entry]
    if not learned:
        return []
    first = learned[0]["returns_to_bar"]
    motif = source_motif(melody, (first-1)*16)
    if len(motif) < 3:
        return []
    phrases = []
    for entry in [{"bar": first}, *learned]:
        start = (entry["bar"]-1)*16
        instrumental = entry.get("variant") == "instrumental"
        offsets = [note[0] for note in motif]
        if instrumental:
            # Keep the contour, while giving the note at the end of each idea room to ring.
            offsets = np.rint(np.linspace(0, 26, len(motif))).astype(int).tolist()
        positions = [start+offset for offset in offsets]
        pitches = phrase_pitches(motif, positions, harmony, entry.get("transpose", 0), instrumental)
        finish = start+32
        developed = False
        if instrumental and continuation is not None and len(pitches) >= 4:
            window = range(start//8, (start+64)//8)
            voice = sum(max(0, min(pos+duration, start+64)-max(pos, start+32))
                        for pos, _, duration in melody)
            if start+64 <= len(harmony)*8 and voice <= 7 and not any(slot in rests for slot in window):
                from .motif_continuation import develop

                seed = pitches[:4]
                if max(seed) >= 70 and min(seed) >= 58:
                    seed = [pitch-12 for pitch in seed]
                tail = [start+32, start+40, start+48, start+56]
                if isinstance(continuation,dict) and "joint_weights" in continuation:
                    from .joint_motif import develop as develop_events

                    extension = develop_events(continuation,seed,positions[:4],start+64,harmony)
                else:
                    extension = develop(continuation, seed, tail, harmony)
                if extension:
                    positions = positions[:4] + [pos for pos,_ in extension]
                    pitches = seed + [pitch for _,pitch in extension]
                    finish = start+64
                    developed = True
        ends = positions[1:] + [finish]
        phrase = [(pos, min(stop, pos+(11 if developed else 7 if instrumental else 3)), pitch,
                   (94 if instrumental else 69) + (5 if i in (0, len(positions)-1) else 0))
                  for i, (pos, stop, pitch) in enumerate(zip(positions, ends, pitches))]
        phrases.append((entry["bar"], instrumental, phrase))
    return phrases
