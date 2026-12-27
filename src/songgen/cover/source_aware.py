"""Source-aware refinements of the learned band cover (versions B, C, D of the arrangement study).

A  = existing learned cover (band_cover.plan + band_cover.arrange), untouched control.
B  = A + guitar/bass pitches and change times tied to confident source harmony.
C  = A + accompaniment density and accents tied to source bar activity.
D  = B + C (C is applied on top of B's notes).

Everything here is a deterministic post-process of A's role events; no model is trained and the lead
(notes, order, velocity) is never modified.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from ..data.drums import CLASS_INDEX, class_to_gm
from ..tokens.encode import Event
from .band_plan import STEPS
from ..tokens.vocab import N_POS
from .character import track_pitch_events
from .prototype import CHANNELS, PROGRAMS, TICKS_PER_BEAT, TICKS_PER_STEP

SLOT = STEPS                      # 8 sixteenth steps = half bar
BAR = N_POS                       # 16 steps
DEFAULT_VELOCITY = 90
KICK, SNARE, HAT = (CLASS_INDEX[name] for name in ("kick", "snare", "closed_hat"))
TOM_HIGH, TOM_MID, TOM_LOW = (CLASS_INDEX[name] for name in ("tom_high", "tom_mid", "tom_low"))
CRASH = CLASS_INDEX["crash"]
ALL_CHANNELS = {**CHANNELS, "guitar_feature": 3}
ALL_PROGRAMS = {**PROGRAMS, "guitar_feature": 30}


@dataclass(frozen=True)
class Note:
    role: str
    step: int          # absolute sixteenth step inside the window
    pitch: int         # MIDI pitch, or drum class index for drums
    dur: int
    vel: int = DEFAULT_VELOCITY

    @property
    def bar(self):
        return self.step // BAR

    @property
    def pos(self):
        return self.step % BAR


def to_notes(roles):
    """Convert band_cover.arrange() output (role -> Event list) to Note objects."""
    return [Note(role, e.bar * BAR + e.pos, e.value, e.dur)
            for role, events in roles.items() for e in sorted(events)]


def lead_signature(notes):
    return sorted((n.step, n.pitch, n.dur, n.vel) for n in notes if n.role == "lead")


def _role(notes, role):
    return [n for n in notes if n.role == role]


def _rest(notes, *roles):
    return [n for n in notes if n.role not in roles]


# ---------------------------------------------------------------------------------------------
# Source analysis
# ---------------------------------------------------------------------------------------------

def slice_parts(parts, start_bar, bars):
    """Source note parts re-based so that the chosen window starts at step 0 (onsets only)."""
    lo, hi = start_bar * BAR, (start_bar + bars) * BAR
    return {key: [(pos - lo, pitch, min(dur, hi - pos)) for pos, pitch, dur in notes if lo <= pos < hi]
            for key, notes in parts.items()}


def bar_activity(window_parts, lead_key, bars):
    """Distinct (role, step) accompaniment attacks per bar (same definition as the benchmark metric)."""
    attacks = [set() for _ in range(bars)]
    for key, notes in window_parts.items():
        if key == lead_key:
            continue
        role = "drums" if key[1] == 9 else "bass" if 32 <= key[2] <= 39 else "harmony"
        for pos, _, _ in notes:
            if 0 <= pos < bars * BAR:
                attacks[pos // BAR].add((role, pos))
    return np.array([len(a) for a in attacks], dtype=float)


def activity_levels(counts, deadband=0.2, *, full_song=False):
    """0..1 level per bar.

    Short-window mode uses the window median with a +-20% deadband.
    Full-song mode normalizes across active (non-silent) bars using the 15th..85th percentile range
    so sparse intros/verses contrast cleanly with choruses while silent bars remain 0.0.
    """
    counts = np.asarray(counts, dtype=float)
    if full_song:
        active = counts[counts > 0]
        if not len(active):
            return np.zeros(len(counts), dtype=float), True
        lo, hi = np.quantile(active, (0.15, 0.85))
        if hi <= 0 or (hi - lo) / hi < 0.18:
            levels = np.where(counts > 0, 0.5, 0.0)
            return levels, True
        levels = np.where(counts > 0, np.clip((counts - lo) / (hi - lo), 0.0, 1.0), 0.0)
        return levels, False
    median = float(np.median(counts)) if len(counts) else 0.0
    if median <= 0:
        return np.full(len(counts), 0.5), True
    ratio = counts / median
    levels = np.clip((ratio - 0.6) / 0.8, 0.0, 1.0)
    return levels, bool(np.all(np.abs(ratio - 1) <= deadband))


def detect_section_transitions(levels, counts, lead_bars, bars, min_gap=4):
    """Identify verified structural transitions from source bar activity and silent-lead breaks."""
    rising, falling, breaks = [], [], []
    run_start = None
    for b in range(bars):
        if counts[b] > 0 and not lead_bars[b]:
            if run_start is None:
                run_start = b
        else:
            if run_start is not None and b - run_start >= 4:
                breaks.append((run_start, b))
            run_start = None
    if run_start is not None and bars - run_start >= 4:
        breaks.append((run_start, bars))

    break_starts = {s for s, _ in breaks}
    break_ends = {e for _, e in breaks if e < bars}
    last_rise = -min_gap
    last_fall = -min_gap
    for b in range(1, bars):
        if counts[b] <= 0:
            continue
        delta = float(levels[b] - levels[b - 1])
        was_silent = counts[b - 1] <= 0
        if not was_silent and (delta >= 0.28 or (b in break_ends and levels[b] >= 0.55) or (b in break_starts and delta >= 0.15)):
            if b - last_rise >= min_gap:
                rising.append(b)
                last_rise = b
        elif not was_silent and delta <= -0.28:
            if b - last_fall >= min_gap:
                falling.append(b)
                last_fall = b
    return {"rising_bars_one_based": [b + 1 for b in rising],
            "falling_bars_one_based": [b + 1 for b in falling],
            "instrumental_breaks_one_based": [[s + 1, e] for s, e in breaks],
            "_rising": rising, "_falling": falling, "_breaks": breaks}


def find_solo_window(lead_notes, counts, bars, solo_bars=4):
    """Find the best genuine >=solo_bars silent-lead gap with active backing (never cuts lead or adds bars)."""
    lead_on = lead_activity(lead_notes, bars, min_onsets=1)
    candidates = []
    b = 0
    while b < bars:
        if counts[b] > 0 and not lead_on[b]:
            s = b
            while b < bars and counts[b] > 0 and not lead_on[b]:
                b += 1
            length = b - s
            if length >= solo_bars:
                internal = s > 0 and b < bars and any(lead_on[:s]) and any(lead_on[b:])
                offset = 1 if length >= solo_bars + 2 else 0
                first = s + offset
                candidates.append((int(internal), length, -abs((first + solo_bars / 2) - bars * 0.55), first))
        else:
            b += 1
    if not candidates:
        return None
    _, _, _, first = max(candidates)
    return (first + 1, first + 1 + solo_bars)  # 1-based [first, end)


def build_solo_notes(lead_notes, chords, first_bar_one_based, solo_bars=4):
    """Compose a 4-bar motif-derived lead guitar solo fitting the source harmony in an existing vocal gap."""
    start_step = (first_bar_one_based - 1) * BAR
    end_step = start_step + solo_bars * BAR

    def chord_at(step):
        slot = min(len(chords) - 1, max(0, step // SLOT))
        c = chords[slot]
        if c is not None:
            return c.root, tuple(c.tones)
        for d in range(1, len(chords)):
            for k in (slot - d, slot + d):
                if 0 <= k < len(chords) and chords[k] is not None:
                    return chords[k].root, tuple(chords[k].tones)
        return 0, (0, 4, 7)

    def chord_tones(step, lo=60, hi=79):
        root, tones = chord_at(step)
        return [p for p in range(lo, hi + 1) if (p - root) % 12 in tones]

    pc_weights = np.zeros(12)
    for slot in range(start_step // SLOT, min(len(chords), end_step // SLOT)):
        root, tones = chord_at(slot * SLOT)
        for t in tones:
            pc_weights[(root + t) % 12] += 1
    major = np.array([0, 2, 4, 5, 7, 9, 11])
    scale = set(max(((major + r) % 12 for r in range(12)), key=lambda pcs: pc_weights[pcs].sum()).tolist())

    preceding = [n for n in sorted(lead_notes) if max(0, start_step - 96) <= n[0] < start_step]
    if len(preceding) < 4:
        preceding = [n for n in sorted(lead_notes) if n[0] < start_step][-8:] or sorted(lead_notes)[:8]
    best_win = []
    for i in range(max(0, len(preceding) - 3)):
        win = preceding[i:i + 4]
        if win[-1][0] - win[0][0] <= 24:
            if len({n[1] for n in win}) >= len({n[1] for n in best_win}):
                best_win = win
    if not best_win:
        best_win = preceding[:4]

    if best_win:
        raw_pitches = [n[1] for n in best_win]
        raw_gaps = np.diff([n[0] for n in best_win])
        call_offsets = [0, *np.cumsum(np.clip(raw_gaps, 2, 4)).tolist()]
        call_offsets = [min(12, o) for o in call_offsets]
        shift = 12 * round((67 - float(np.median(raw_pitches))) / 12)
        call_pitches = []
        for idx, (off, p) in enumerate(zip(call_offsets, raw_pitches)):
            cand = int(np.clip(p + shift, 60, 74))
            if idx in (0, len(raw_pitches) - 1):
                cand = min(chord_tones(start_step + off, 60, 76), key=lambda q: abs(q - cand))
            call_pitches.append(cand)
    else:
        call_offsets = [0, 3, 6, 10]
        call_pitches = [min(chord_tones(start_step + o, 62, 74), key=lambda q: abs(q - t))
                        for o, t in zip(call_offsets, (64, 67, 69, 67))]

    # Bar 1: Call (motif statement)
    events = []
    for off, p in zip(call_offsets, call_pitches):
        events.append((start_step + off, p, 96))

    # Bar 2: Response (answering contour landing on Bar 2 chord tones)
    resp_offsets = [0, 2, 6, 8, 12]
    base_resp = [call_pitches[0] + 2, call_pitches[min(1, len(call_pitches) - 1)] + 2,
                 call_pitches[min(2, len(call_pitches) - 1)] + 3, call_pitches[-1] + 2, call_pitches[-1] + 4]
    for i, (off, target) in enumerate(zip(resp_offsets, base_resp)):
        pos = start_step + BAR + off
        pool = chord_tones(pos, 62, 78) if i in (0, 2, 4) else [q for q in range(62, 78) if q % 12 in scale]
        p = min(pool or chord_tones(pos, 62, 78), key=lambda q: abs(q - target) + (2 if events and q == events[-1][1] else 0))
        events.append((pos, p, 100 if i in (0, 4) else 92))

    # Bar 3: Build/climb toward Bar 4 resolution chord tone
    bar4_root, _ = chord_at(start_step + 3 * BAR)
    bar4_pool = chord_tones(start_step + 3 * BAR, 69, 79)
    resolved = min(bar4_pool, key=lambda q: (0 if (q - bar4_root) % 12 in (0, 7) else 1, abs(q - 74)))
    climb_offsets = [0, 2, 4, 6, 8, 10, 12, 14]
    low_start = max(62, events[-1][1] - 2)
    prev = events[-1][1]
    for i, off in enumerate(climb_offsets):
        pos = start_step + 2 * BAR + off
        target = float(np.interp(i, [0, len(climb_offsets) - 1], [low_start, resolved - 1]))
        ct = set(chord_tones(pos, 60, resolved))
        pool = [q for q in range(60, resolved) if q % 12 in scale or q in ct]
        p = min(pool or list(ct), key=lambda q: abs(q - target) + 0.4 * abs(q - prev) + (2.5 if q == prev else 0) + (0.9 if off % 4 == 0 and q not in ct else 0))
        events.append((pos, p, 94 + 2 * i))
        prev = p

    # Bar 4: Resolution + brief turnaround
    events.append((start_step + 3 * BAR, resolved, 114))
    turn_pool = chord_tones(start_step + 3 * BAR + 12, 64, 76)
    turn_pitch = min(turn_pool, key=lambda q: abs(q - (resolved - 2)) + (2 if q == resolved else 0))
    events.append((start_step + 3 * BAR + 12, turn_pitch, 102))

    solo = []
    for i, (pos, pitch, vel) in enumerate(events):
        nxt_pos = events[i + 1][0] if i + 1 < len(events) else end_step
        dur = max(1, min(nxt_pos - pos, 12 if pos == start_step + 3 * BAR else 4))
        solo.append(Note("guitar_feature", pos, pitch, dur, int(np.clip(vel, 64, 122))))
    return solo


def lead_activity(lead_notes, bars, min_onsets=2):
    onsets = np.zeros(bars)
    for pos, _, _ in lead_notes:
        if 0 <= pos < bars * BAR:
            onsets[pos // BAR] += 1
    return onsets >= min_onsets


def confident_chords(chords):
    """Estimated or marked chords are reliable; None (low confidence/silence) is left to the planner."""
    return list(chords)


# ---------------------------------------------------------------------------------------------
# B: source harmony
# ---------------------------------------------------------------------------------------------

def _steps(notes):
    out = defaultdict(list)
    for n in notes:
        out[n.step].append(n)
    return dict(sorted(out.items()))


def _voicing(chord, style):
    tones = tuple(chord.tones)
    if style == "metal":
        # Power-chord core is kept even when the source chord has a third; the third is answered melodically.
        return (0, 7, 12) if 7 in tones else (*tones, 12)
    return tones


def _color_tone(chord):
    return next((t for t in chord.tones if t in (3, 4)), None)


def apply_source_harmony(notes, chords, style, bars):
    """B: re-pitch guitar/bass on confident slots, anchor attacks on changes, add approach/pickup notes."""
    slots = bars * BAR // SLOT
    guitar, bass = _role(notes, "rhythm"), _role(notes, "bass")
    out, report = _rest(notes, "rhythm", "bass"), defaultdict(int)
    taken = {"rhythm": set(), "bass": set()}
    new = []
    for slot in range(slots):
        chord = chords[slot] if slot < len(chords) else None
        lo, hi = slot * SLOT, (slot + 1) * SLOT
        g_slot = [n for n in guitar if lo <= n.step < hi]
        b_slot = [n for n in bass if lo <= n.step < hi]
        if chord is None:
            new += g_slot + b_slot
            report["slots_left_to_planner"] += 1
            continue
        previous = chords[slot - 1] if slot else None
        changed = slot == 0 or previous is None or (previous.root, previous.tones) != (chord.root, chord.tones)
        nxt = chords[slot + 1] if slot + 1 < slots and slot + 1 < len(chords) else None
        report["slots_edited"] += 1
        voicing = _voicing(chord, style)
        g_root = 40 + (chord.root - 40) % 12
        b_root = 28 + (chord.root - 28) % 12
        b_first = 28 + (chord.bass - 28) % 12
        if len(chord.tones) <= 2:
            report["power_chord_slots_kept_as_power"] += 1
        g_groups, b_steps = _steps(g_slot), sorted({n.step for n in b_slot})
        g_dur = {s: max(n.dur for n in g) for s, g in g_groups.items()}
        b_dur = {s: max(n.dur for n in b_slot if n.step == s) for s in b_steps}
        if changed:
            if lo not in g_dur:
                later = [s for s in g_dur if s > lo]
                g_dur[lo] = min(4, (min(later) - lo) if later else 4)
                report["guitar_anchors_added"] += 1
            if lo not in b_dur:
                later = [s for s in b_dur if s > lo]
                b_dur[lo] = min(4, (min(later) - lo) if later else 4)
                report["bass_anchors_added"] += 1
        for step, dur in sorted(g_dur.items()):
            new += [Note("rhythm", step, g_root + tone, dur) for tone in voicing]
        for index, (step, dur) in enumerate(sorted(b_dur.items())):
            new.append(Note("bass", step, b_first if index == 0 and changed else b_root, dur))
        # melodic answer carrying major/minor colour while the chord stays a power chord (metal only)
        colour = _color_tone(chord)
        free_g = lambda s: s not in g_dur and s - 1 not in g_dur
        if style == "metal" and colour is not None and len(chord.tones) > 2 and free_g(lo + 6):
            new.append(Note("rhythm", lo + 6, g_root + 12 + colour, 1))
            report["melodic_colour_answers"] += 1
        # approach / pickup notes before a confident change of root
        if nxt is not None and nxt.root != chord.root:
            target = 28 + (nxt.root - 28) % 12
            direction = -1 if (nxt.root - chord.root) % 12 <= 6 else 1     # approach from the near side
            if lo + 7 not in b_dur and lo + 6 not in b_dur:
                new.append(Note("bass", lo + 7, target + direction, 1))
                report["bass_approach_notes"] += 1
            if lo + 7 not in g_dur and lo + 6 not in g_dur and free_g(lo + 7):
                new.append(Note("rhythm", lo + 7, 40 + (nxt.root - 40) % 12, 1))
                report["guitar_pickups"] += 1
    return out + new, dict(report)


# ---------------------------------------------------------------------------------------------
# C: source activity, accents, riff core
# ---------------------------------------------------------------------------------------------

def _tier(level, flat):
    if flat:
        return "mid"
    return "low" if level < 0.34 else "high" if level > 0.66 else "mid"


def _template(notes_at):
    return [(n.pitch, n.dur) for n in notes_at]


def apply_source_activity(notes, levels, flat, lead_bars, bars, style, phrase_bars=4, *,
                          full_song=False, counts=None, rests=(), solo_window=None):
    """C: density by tier, riff core repeat, transition-gated fills, structure-derived velocities."""
    report = defaultdict(int)
    rest_set = set(rests)
    counts_arr = np.asarray(counts, dtype=float) if counts is not None else np.ones(bars, dtype=float)
    tiers = ["silent" if (full_song and counts_arr[b] <= 0) else _tier(levels[b], flat) for b in range(bars)]
    guitar = [n for n in _role(notes, "rhythm") if (n.step // SLOT) not in rest_set]
    bass = [n for n in _role(notes, "bass") if (n.step // SLOT) not in rest_set]
    drums = [n for n in _role(notes, "drums") if (n.step // SLOT) not in rest_set]
    others = _rest(notes, "rhythm", "bass", "drums")
    g_by, b_by = _steps(guitar), _steps(bass)

    def template_for(by, step):
        before = [s for s in by if s <= step]
        return by[max(before)] if before else (by[min(by)] if by else [])

    g_new, b_new = dict(g_by), dict(b_by)
    for bar in range(bars):
        lo, hi = bar * BAR, (bar + 1) * BAR
        tier, lead_on = tiers[bar], bool(lead_bars[bar])
        in_bar = lambda d: sorted(s for s in d if lo <= s < hi)
        if tier == "silent":
            for s in in_bar(g_new):
                del g_new[s]
            for s in in_bar(b_new):
                del b_new[s]
        elif tier == "low":
            for s in in_bar(g_new):
                if s % 4 and len(in_bar(g_new)) > 1:
                    del g_new[s]; report["guitar_attacks_removed"] += 1
            for s in in_bar(b_new):
                if s % BAR not in (0, 8) and len(in_bar(b_new)) > 1 and (s % SLOT):
                    del b_new[s]; report["bass_attacks_removed"] += 1
        elif tier == "mid" and lead_on and not flat:
            for s in in_bar(g_new):
                if s % 2 and len(in_bar(g_new)) > 1:
                    del g_new[s]; report["guitar_attacks_removed"] += 1
        elif tier == "high" and not lead_on:
            for s in range(lo + 2, hi, 4):
                if s not in g_new and g_new and template_for(g_new, s):
                    g_new[s] = [replace(n, step=s, dur=1) for n in template_for(g_new, s)]
                    report["guitar_attacks_added"] += 1
                if s not in b_new and b_new and template_for(b_new, s):
                    b_new[s] = [replace(n, step=s, dur=1) for n in template_for(b_new, s)]
                    report["bass_attacks_added"] += 1

    slot_steps = lambda new, slot: sorted(s for s in new if slot * SLOT <= s < (slot + 1) * SLOT)
    lowest = lambda new, steps: min(n.pitch for s in steps for n in new[s])
    shape = lambda new, steps, low: {(n.pitch - low) % 12 for s in steps for n in new[s]}

    def copy_riff_pair(src_bar, dst_bar):
        for slot_off in range(min(4, 2 * phrase_bars)):
            s_slot, d_slot = src_bar * 2 + slot_off, dst_bar * 2 + slot_off
            if d_slot >= bars * 2 or s_slot in rest_set or d_slot in rest_set:
                continue
            for new in (g_new, b_new):
                src_steps, dst_steps = slot_steps(new, s_slot), slot_steps(new, d_slot)
                if not src_steps or not dst_steps:
                    continue
                s_low, d_low = lowest(new, src_steps), lowest(new, dst_steps)
                same_shape = shape(new, src_steps, s_low) == shape(new, dst_steps, d_low)
                if tiers[s_slot // 2] == tiers[d_slot // 2] and same_shape:
                    shift = ((d_low - s_low + 6) % 12) - 6
                    copy = {s + (d_slot - s_slot) * SLOT: [replace(n, step=s + (d_slot - s_slot) * SLOT,
                                                                   pitch=int(np.clip(n.pitch + shift, 0, 127)))
                                                            for n in new[s]] for s in src_steps}
                    for s in dst_steps:
                        del new[s]
                    new.update(copy)
                    report["riff_slots_copied_exactly"] += 1
                else:
                    for s in src_steps:
                        key = s + (d_slot - s_slot) * SLOT
                        if s % 4 == 0 and key not in new:
                            new[key] = [replace(n, step=key) for n in template_for(new, key)]
                            report["riff_core_steps_restored"] += 1

    transitions = None
    if not full_song:
        for offset in range(phrase_bars, bars, phrase_bars):
            copy_riff_pair(0, offset)
        if bars > phrase_bars:
            push, last = bars - 2, bars - 1
            for new in (g_new, b_new):
                s = push * BAR + 14
                if s not in new and new:
                    new[s] = [replace(n, step=s, dur=1) for n in template_for(new, s)]
                    report["phrase2_pushes"] += 1
            for new, is_guitar in ((g_new, True), (b_new, False)):
                lo = last * BAR
                keep = {lo, lo + 12}
                for s in [s for s in new if lo <= s < lo + BAR]:
                    if s not in keep:
                        del new[s]
                for s in keep:
                    if s not in new and new:
                        new[s] = [replace(n, step=s, dur=4 if s == lo + 12 else 8) for n in template_for(new, s)]
                if lo in new:
                    new[lo] = [replace(n, dur=8) for n in new[lo]]
                if lo + 12 in new:
                    new[lo + 12] = [replace(n, dur=3) for n in new[lo + 12]]
            report["phrase2_ending_bars"] += 1
            for s in [s for s in g_new if push * BAR <= s < (push + 1) * BAR and s % 4]:
                g_new[s] = [replace(n, dur=1) for n in g_new[s]]
                report["phrase2_staccato"] += 1
    else:
        transitions = detect_section_transitions(levels, counts_arr, lead_bars, bars)
        b = 0
        while b < bars:
            if tiers[b] == "silent":
                b += 1
                continue
            run_s = b
            while b < bars and tiers[b] == tiers[run_s]:
                b += 1
            if b - run_s >= 8:
                for offset in range(run_s + 4, b - 1, 4):
                    copy_riff_pair(run_s, offset)
        for entry in transitions["_rising"]:
            prev_bar = entry - 1
            if prev_bar < 0 or tiers[prev_bar] == "silent":
                continue
            for new in (g_new, b_new):
                s = prev_bar * BAR + 14
                if s not in new and new and (s // SLOT) not in rest_set:
                    new[s] = [replace(n, step=s, dur=1) for n in template_for(new, s)]
                    report["transition_pushes"] += 1
            for s in [s for s in g_new if prev_bar * BAR <= s < (prev_bar + 1) * BAR and s % 4]:
                g_new[s] = [replace(n, dur=1) for n in g_new[s]]
                report["transition_staccato"] += 1
        active_bars = [i for i in range(bars) if counts_arr[i] > 0]
        if active_bars:
            last_bar = active_bars[-1]
            med_active = float(np.median(counts_arr[active_bars]))
            if counts_arr[last_bar] < 0.35 * med_active:
                lo = last_bar * BAR
                for new in (g_new, b_new):
                    for s in [s for s in new if lo < s < lo + BAR]:
                        del new[s]
                    if lo in new:
                        new[lo] = [replace(n, dur=8) for n in new[lo]]
                report["sparse_final_bar_cadence"] = last_bar + 1

    # drums
    d_new = [n for n in drums]
    drop = set()
    add = []
    b_steps = set(b_new)
    active_bars = [i for i in range(bars) if counts_arr[i] > 0]
    last_active = active_bars[-1] if active_bars else bars - 1
    med_active = float(np.median(counts_arr[active_bars])) if active_bars else 1.0
    for bar in range(bars):
        lo, hi = bar * BAR, (bar + 1) * BAR
        tier = tiers[bar]
        bar_d = [n for n in d_new if lo <= n.step < hi]
        if tier == "silent":
            drop.update(bar_d)
        elif tier == "low":
            for n in bar_d:
                if n.pitch == HAT and n.pos % 4:
                    drop.add(n)
                elif n.pitch == KICK and n.pos not in (0, 8) and n.pos % SLOT:
                    drop.add(n)
        elif tier == "high":
            have_hat = {n.step for n in bar_d if n.pitch == HAT}
            for s in range(lo, hi, 2):
                if s not in have_hat and (s // SLOT) not in rest_set:
                    add.append(Note("drums", s, HAT, 0))
            have_kick = {n.step for n in bar_d if n.pitch == KICK}
            for s in sorted(b_steps):
                if lo <= s < hi and s % 4 == 0 and s not in have_kick and (s // SLOT) not in rest_set:
                    add.append(Note("drums", s, KICK, 0))
        if not full_song:
            if bar and not flat and levels[bar] - levels[bar - 1] >= 0.4 and not any(n.pitch == CRASH and n.step == lo for n in bar_d):
                add.append(Note("drums", lo, CRASH, 0)); report["lift_crashes"] += 1
    if not full_song and bars > phrase_bars:
        lo = (bars - 1) * BAR
        for s in (12, 14, 15):
            if not any(n.step == lo + s and n.pitch == SNARE for n in d_new):
                add.append(Note("drums", lo + s, SNARE, 0))
        report["ending_fill_notes"] += 3
    elif full_song and transitions is not None:
        for entry in transitions["_rising"]:
            entry_lo = entry * BAR
            if (entry_lo // SLOT) not in rest_set and not any(n.pitch == CRASH and n.step == entry_lo for n in d_new + add):
                add.append(Note("drums", entry_lo, CRASH, 0))
                report["lift_crashes"] += 1
            prev_bar = entry - 1
            if prev_bar >= 0 and tiers[prev_bar] != "silent":
                plo = prev_bar * BAR
                for n in d_new:
                    if plo + 12 <= n.step < plo + BAR and n.pitch == HAT:
                        drop.add(n)
                for off, drum_cls in ((12, SNARE), (14, TOM_MID), (15, TOM_LOW)):
                    if ((plo + off) // SLOT) not in rest_set:
                        add.append(Note("drums", plo + off, drum_cls, 0))
                report["transition_fills"] += 1
        if counts_arr[last_active] < 0.35 * med_active:
            lo = last_active * BAR
            for n in d_new:
                if lo < n.step < lo + BAR:
                    drop.add(n)
            if not any(n.pitch == CRASH and n.step == lo for n in d_new + add):
                add.append(Note("drums", lo, CRASH, 0))
    report["drum_hits_removed"] = len(drop)
    report["drum_hits_added"] = len(add)
    d_new = [n for n in d_new if n not in drop] + add

    flat_notes = [n for group in g_new.values() for n in group] + [n for group in b_new.values() for n in group]
    shaped = assign_velocities(flat_notes + d_new + others, levels, lead_bars, bars, phrase_bars,
                               full_song=full_song, solo_window=solo_window)
    if transitions is not None:
        report["transitions"] = {k: v for k, v in transitions.items() if not k.startswith("_")}
    return shaped, dict(report), tiers


def assign_velocities(notes, levels, lead_bars, bars, phrase_bars=4, *, full_song=False, solo_window=None):
    """Velocity from beat strength, guitar/bass/kick coincidence, riff-core steps and section energy."""
    bass_steps = {n.step for n in notes if n.role == "bass"}
    kick_steps = {n.step for n in notes if n.role == "drums" and n.pitch == KICK}
    guitar_steps = {n.step for n in notes if n.role == "rhythm"}
    core = {n.pos for n in notes if n.role == "rhythm" and n.bar % phrase_bars < 2 and n.pos % 4 == 0}
    solo_lo, solo_hi = ((solo_window[0] - 1) * BAR, (solo_window[1] - 1) * BAR) if solo_window else (-1, -1)
    out = []
    for n in notes:
        if n.role in ("lead", "guitar_feature"):
            out.append(n); continue
        lvl = float(levels[min(n.bar, bars - 1)])
        base = (66 + round(36 * lvl)) if full_song else (72 + round(28 * lvl))
        beat = 10 if n.pos == 0 else 6 if n.pos == 8 else 3 if n.pos % 4 == 0 else -2 if n.pos % 2 == 0 else -8
        together = (n.step in bass_steps) + (n.step in kick_steps) + (n.step in guitar_steps)
        if n.role == "rhythm":
            vel = base + beat + (8 if together >= 3 else 4 if together == 2 else -2)
            vel += 4 if n.pos in core and n.bar % phrase_bars < 2 else 0
            vel -= 6 if lead_bars[min(n.bar, bars - 1)] else 0
            if solo_lo <= n.step < solo_hi:
                vel -= 8
        elif n.role == "bass":
            vel = base - 2 + beat + (5 if n.step in kick_steps else 0)
        else:
            if n.pitch == KICK:
                vel = base + 4 + (8 if n.pos == 0 else 0) + (6 if n.step in bass_steps else 0)
            elif n.pitch == SNARE:
                vel = base + 6 + (10 if n.pos in (4, 12) else -14)
            elif n.pitch == CRASH:
                vel = 112
            elif n.pitch in (TOM_HIGH, TOM_MID, TOM_LOW):
                vel = base + 8
            else:
                vel = base - 8 + (6 if n.pos % 4 == 0 else 0 if n.pos % 4 == 2 else -10)
        if not full_song and n.bar >= phrase_bars and n.role != "drums":
            vel += 3          # the answer phrase is played slightly more firmly
        out.append(replace(n, vel=int(np.clip(vel, 24, 127))))
    return out


def write_notes_midi(path, notes, tempo, *, bars, programs=None):
    programs = ALL_PROGRAMS if programs is None else {**ALL_PROGRAMS, **programs}
    midi = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    midi.add_track().extend([MetaMessage("time_signature"), MetaMessage("set_tempo", tempo=bpm2tempo(tempo))])
    total = bars * N_POS * TICKS_PER_STEP
    roles_order = ["lead", "bass", "rhythm", "drums"]
    if any(n.role == "guitar_feature" for n in notes):
        roles_order.append("guitar_feature")
    for role in roles_order:
        track = MidiTrack(); midi.tracks.append(track); track.name = role
        channel = ALL_CHANNELS[role]
        if role in programs:
            track.append(Message("program_change", channel=channel, program=programs[role]))
        messages, next_start = [], {}
        for n in reversed(sorted((n for n in notes if n.role == role), key=lambda n: (n.step, n.pitch, n.dur))):
            start = n.step * TICKS_PER_STEP
            drum = role == "drums"
            pitch = class_to_gm(n.pitch) if drum else n.pitch
            end = start + (TICKS_PER_STEP // 2 if drum else n.dur * TICKS_PER_STEP)
            end = min(end, next_start.get(pitch, total))
            if start >= end:
                continue
            messages.extend(((start, 1, pitch, n.vel), (end, 0, pitch, 0)))
            next_start[pitch] = start
        previous = 0
        for tick, on, pitch, vel in sorted(messages, key=lambda m: m[:3]):
            track.append(Message("note_on" if on else "note_off", channel=channel, note=pitch,
                                 velocity=vel if on else 0, time=tick - previous))
            previous = tick
        track.append(MetaMessage("end_of_track", time=total - previous))
    midi.save(path)


def preserve_source_lead_and_tempo(path, source, lead_key, start_bar, bars, tempo_override=None):
    """Copy exact source tempo map and source lead notes/durations/velocities without altering accompaniment."""
    generated = MidiFile(path)
    ticks = source.ticks_per_beat
    offset = (start_bar - 1) * 4 * ticks
    limit = bars * 4 * ticks
    end_tick = offset + limit
    initial_tempo = bpm2tempo(tempo_override) if tempo_override is not None else 500000
    tempos = {}
    keys = {}
    for track in source.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo" and tempo_override is None:
                if tick <= offset:
                    initial_tempo = msg.tempo
                elif tick < end_tick:
                    tempos[tick - offset] = msg.tempo
            elif msg.type == "key_signature":
                if tick <= offset:
                    keys[0] = msg.key
                elif tick < end_tick:
                    keys[tick - offset] = msg.key
    tempos.setdefault(0, initial_tempo)

    conductor = [(0, MetaMessage("time_signature", numerator=4, denominator=4))]
    conductor.extend((t, MetaMessage("set_tempo", tempo=v)) for t, v in sorted(tempos.items()))
    conductor.extend((t, MetaMessage("key_signature", key=v)) for t, v in sorted(keys.items()))

    def make_track(events, name=None):
        tr = MidiTrack()
        if name:
            tr.name = name
        clock = 0
        for tick, order, msg in sorted(events, key=lambda item: (item[0], item[1])):
            tick = max(clock, min(limit, tick))
            tr.append(msg.copy(time=tick - clock))
            clock = tick
        tr.append(MetaMessage("end_of_track", time=max(0, limit - clock)))
        return tr

    output = MidiFile(ticks_per_beat=ticks, charset=source.charset)
    output.tracks.append(make_track([(t, 0, m) for t, m in conductor]))
    lead_program = lead_key[2] if lead_key[1] != 9 else 30
    for track in generated.tracks[1:]:
        events = []
        if track.name == "lead":
            ch = ALL_CHANNELS["lead"]
            events.append((0, 0, Message("program_change", channel=ch, program=lead_program)))
            for s_on, s_off, pitch, vel in track_pitch_events(source, lead_key):
                if offset <= s_on < end_tick and s_off > s_on:
                    rel_on = s_on - offset
                    rel_off = min(s_off, end_tick) - offset
                    events.append((rel_on, 2, Message("note_on", channel=ch, note=pitch, velocity=vel)))
                    events.append((rel_off, 1, Message("note_off", channel=ch, note=pitch, velocity=0)))
        else:
            pos = 0
            for msg in track:
                pos += msg.time
                if msg.is_meta:
                    continue
                tick = min(limit, round(pos * ticks / TICKS_PER_BEAT))
                order = 0 if msg.type == "program_change" else (1 if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0) else 2)
                events.append((tick, order, msg))
        output.tracks.append(make_track(events, track.name))
    output.save(path)


def build_versions(a_notes, chords, levels, flat, lead_bars, style, bars, *,
                   full_song=False, counts=None, rests=(), solo_notes=(), solo_window=None):
    """Return {version: notes} and per-version edit reports. A is returned untouched."""
    b_notes, b_report = apply_source_harmony(a_notes, chords, style, bars)
    c_notes, c_report, tiers = apply_source_activity(
        a_notes, levels, flat, lead_bars, bars, style,
        full_song=full_song, counts=counts, rests=rests, solo_window=solo_window,
    )
    d_notes, d_report, _ = apply_source_activity(
        b_notes, levels, flat, lead_bars, bars, style,
        full_song=full_song, counts=counts, rests=rests, solo_window=solo_window,
    )
    if solo_notes:
        d_notes = d_notes + list(solo_notes)
        d_report["solo_notes_added"] = len(solo_notes)
    return ({"A": a_notes, "B": b_notes, "C": c_notes, "D": d_notes},
            {"B": b_report, "C": c_report, "D": {"harmony": b_report, "activity": d_report}, "tiers": tiers})
