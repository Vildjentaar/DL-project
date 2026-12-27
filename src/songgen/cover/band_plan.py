"""Shared half-bar chord and groove representation for a rock accompaniment."""

import numpy as np

from ..data.drums import CLASS_INDEX

STEPS = 8
SLOTS = 16
FEATURES = 20
STYLES = {"unknown": 0, "rock": 1, "metal": 2}
CHORD_STEPS = ((0, 4, 7), (0, 3, 7), (0, 7))
QUALITY = ("major", "minor", "power")
CHORDS = [(root, quality) for root in range(12) for quality in range(3)]
TEMPLATE = np.zeros((36, 12), dtype=np.float32)
for index, (root, quality) in enumerate(CHORDS):
    TEMPLATE[index, [(root + interval) % 12 for interval in CHORD_STEPS[quality]]] = 1
DRUM_ROLES = tuple(CLASS_INDEX[name] for name in ("kick", "snare", "closed_hat"))


def pitch_histogram(notes, start, stop):
    counts = np.zeros(12, dtype=np.float32)
    for pos, pitch, duration in notes:
        overlap = min(pos + duration, stop) - max(pos, start)
        if overlap > 0:
            counts[pitch % 12] += overlap
    return counts


def melody_features(notes):
    x = np.zeros((SLOTS, FEATURES), dtype=np.float32)
    for slot in range(SLOTS):
        start = slot * STEPS
        hist = pitch_histogram(notes, start, start + STEPS)
        x[slot, :12] = hist / max(1, hist.sum())
    for pos, _, _ in notes:
        slot, step = divmod(pos, STEPS)
        if 0 <= slot < SLOTS:
            x[slot, 12 + step] = 1
    return x


def monophonic(notes):
    highest = {}
    for pos, pitch, duration in notes:
        if pos not in highest or pitch > highest[pos][1]:
            highest[pos] = (pos, pitch, duration)
    ordered = sorted(highest.values())
    return [(pos, pitch, min(duration, ordered[i+1][0] - pos) if i + 1 < len(ordered) else duration)
            for i, (pos, pitch, duration) in enumerate(ordered)]


def observed_plan(parts):
    chord = np.full(SLOTS, -100, dtype=np.int64)
    groove = np.zeros((SLOTS, 5, STEPS), dtype=np.float32)
    for role, index in (("bass", 0), ("rhythm", 1)):
        for pos, _, _ in parts[role]:
            slot, step = divmod(pos, STEPS)
            groove[slot, index, step] = 1
    for pos, drum, _ in parts["drums"]:
        if drum in DRUM_ROLES:
            slot, step = divmod(pos, STEPS)
            groove[slot, 2 + DRUM_ROLES.index(drum), step] = 1
    for slot in range(SLOTS):
        start = slot * STEPS
        bass = pitch_histogram(parts["bass"], start, start + STEPS)
        guitar = pitch_histogram(parts["rhythm"], start, start + STEPS)
        if bass.sum() < 2 or guitar.sum() < 4:
            continue
        bass /= bass.sum()
        guitar /= guitar.sum()
        scores = TEMPLATE @ guitar + 1.15 * np.repeat(bass, 3)
        for index, (root, quality) in enumerate(CHORDS):
            if quality != 2 and guitar[(root + CHORD_STEPS[quality][1]) % 12] < 0.12:
                scores[index] -= 0.25
        best = int(scores.argmax())
        if scores[best] >= 0.85:
            chord[slot] = best
    return chord, groove


def smooth_chords(log_scores):
    # A small change cost suppresses single-slot chord flicker.
    roots = np.repeat(np.arange(12), 3)
    quality = np.tile(np.arange(3), 12)
    transition = -0.24 * (roots[:, None] != roots) - 0.06 * (quality[:, None] != quality)
    costs = log_scores[0]
    backtrace = []
    for emission in log_scores[1:]:
        scores = costs[:, None] + transition
        parents = scores.argmax(axis=0)
        costs = scores[parents, np.arange(36)] + emission
        backtrace.append(parents)
    path = [int(costs.argmax())]
    for parents in reversed(backtrace):
        path.append(int(parents[path[-1]]))
    return path[::-1]
