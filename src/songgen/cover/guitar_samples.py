"""Build and play a palm-mute bank from labelled electric-guitar recordings."""

from collections import defaultdict
from io import BytesIO
from zipfile import ZipFile

from mido import MidiFile
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


def build_bank(archive, output):
    import soundfile as sf

    with ZipFile(archive) as dataset:
        path = "P1_techniques"
        midi = MidiFile(file=BytesIO(dataset.read(f"{path}/midi/midi_PalmMute.mid")))
        di, rate = sf.read(BytesIO(dataset.read(f"{path}/audio/directinput/directinput_PalmMute.wav")),
                           dtype="float32")
    samples, pitches = [], []
    time, last_attack = 0.0, -1.0
    hop = rate // 250
    highpass = butter(2, 65, "highpass", fs=rate, output="sos")
    cabinet = butter(2, 4700, "lowpass", fs=rate, output="sos")
    for msg in midi:
        time += msg.time
        if msg.type != "note_on" or msg.velocity < 85 or time-last_attack < 0.25:
            continue
        left = max(0, round((time-0.12)*rate))
        right = min(len(di), round((time+0.20)*rate))
        window = di[left:left + (right-left)//hop*hop].reshape(-1, hop)
        if len(window) < 6:
            continue
        envelope = np.sqrt(np.mean(np.square(window), axis=1))
        if envelope.max() < 0.003:
            continue
        trigger = int(np.flatnonzero(envelope >= 0.19*envelope.max())[0])
        if abs((left + trigger*hop)/rate - time) > 0.115:
            continue
        start = max(0, left + (trigger-1)*hop)
        chunk = di[start:start+round(0.28*rate)].copy()
        if len(chunk) < round(0.28*rate):
            continue
        chunk = sosfilt(highpass, chunk)
        level = np.quantile(np.abs(chunk[:rate//16]), 0.92)
        chunk = sosfilt(cabinet, np.tanh(chunk * 1.6 / max(0.003, level)))
        fade = rate // 80
        chunk[-fade:] *= np.linspace(1, 0, fade)
        chunk = resample_poly(chunk, 147, 160).astype(np.float32)
        samples.append(chunk)
        pitches.append(msg.note)
        last_attack = time
    if len(set(pitches)) < 12:
        raise ValueError("The archive did not produce a playable sample bank")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, samples=np.stack(samples), pitches=np.asarray(pitches), rate=44100)
    return {"takes": len(samples), "distinct_pitches": len(set(pitches)),
            "lowest_pitch": min(pitches), "highest_pitch": max(pitches)}


def render_muted(midi, names, bank, rate, seconds_by_tick):
    with np.load(bank, allow_pickle=False) as data:
        samples, registered = data["samples"], data["pitches"]
        if int(data["rate"]) != rate:
            raise ValueError("Palm-mute sample bank uses a different rate")
    result = np.zeros((round(seconds_by_tick[-1] * rate) + rate//2, 2), dtype=np.float32)
    max_tick_idx = len(seconds_by_tick) - 1
    for track in (t for t in midi.tracks if t.name in names):
        right = track.name.endswith("_R")
        pan = np.array([0.28, 0.96] if right else [0.96, 0.28], dtype=np.float32)
        tick = 0
        playing = {}
        events = []
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity:
                playing[msg.note] = (tick, msg.velocity)
            elif msg.type in {"note_on", "note_off"} and msg.note in playing:
                attack, velocity = playing.pop(msg.note)
                events.append((attack, tick, msg.note, velocity))
        if not events:
            continue
        # Cluster simultaneous / strummed palm-mute strikes so polyphonic chords get
        # subtle downstroke pick-rake, clean next-attack choking, and smooth raised-cosine decay.
        events.sort(key=lambda e: (e[0], e[2]))
        tol_ticks = max(1, midi.ticks_per_beat // 24)
        clusters = []
        for ev in events:
            if clusters and ev[0] - clusters[-1][0][0] <= tol_ticks:
                clusters[-1].append(ev)
            else:
                clusters.append([ev])

        counts = defaultdict(int)
        for ci, cluster in enumerate(clusters):
            # Respect intentional MIDI strum/pick-direction order when notes already carry non-zero onset spread
            # (e.g., high-to-low upstroke vs low-to-high downstroke); apply default low-to-high rake only on simultaneous hits.
            has_midi_strum = any(ev[0] != cluster[0][0] for ev in cluster)
            if has_midi_strum:
                cluster.sort(key=lambda e: (e[0], e[2]))
            else:
                cluster.sort(key=lambda e: e[2])  # low-to-high downstroke rake
            c_start_sec = float(seconds_by_tick[min(cluster[0][0], max_tick_idx)])
            next_start_sec = (
                float(seconds_by_tick[min(clusters[ci + 1][0][0], max_tick_idx)])
                if ci + 1 < len(clusters)
                else c_start_sec + 0.50
            )
            n_notes = len(cluster)
            # Mild polyphony compensation so 3-note chugs remain tight instead of spiking into clicks
            poly_scale = 1.0 / (n_notes ** 0.32)
            for ni, (attack, off_tick, pitch, velocity) in enumerate(cluster):
                distance = np.abs(registered - pitch)
                candidates = np.flatnonzero(distance == distance.min())
                # Alternate recorded takes on repeated hits and across stereo lanes.
                take = candidates[(counts[pitch] + int(right)) % len(candidates)]
                counts[pitch] += 1
                ratio = 2 ** ((pitch - int(registered[take])) / 12)
                rake_sec = 0.0 if has_midi_strum else (ni * 0.0022)
                start = round((float(seconds_by_tick[min(attack, max_tick_idx)]) + rake_sec) * rate)
                if start >= len(result) - 2:
                    continue
                held_sec = max(0.02, float(seconds_by_tick[min(off_tick, max_tick_idx)]) - float(seconds_by_tick[min(attack, max_tick_idx)]))
                # Natural body ring: allow slower chugs to decay naturally (~165ms min or held+85ms)
                # while cleanly choking at the next attack (+10ms crossfade overlap) on fast 16th runs.
                natural_sec = max(held_sec + 0.085, 0.165)
                choke_sec = max(0.045, (next_start_sec - c_start_sec) + 0.010 - rake_sec)
                target_sec = min(natural_sec, choke_sec)
                ring = min(round(target_sec * rate), round(len(samples[take]) / ratio), len(result) - start)
                if ring < 2:
                    continue
                positions = np.arange(ring) * ratio
                audio = np.interp(positions, np.arange(samples.shape[1]), samples[take]).astype(np.float32)
                # Smooth raised-cosine release prevents abrupt click/sound-effect cutoffs
                release = min(ring, max(round(0.022 * rate), min(round(0.055 * rate), ring // 3)))
                if release > 1:
                    t_rel = np.linspace(0.0, np.pi, release, dtype=np.float32)
                    audio[-release:] *= 0.5 * (1.0 + np.cos(t_rel))
                result[start : start + ring] += audio[:, None] * pan * ((velocity / 127) ** 1.4) * 0.30 * poly_scale
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    print(build_bank(arguments.archive, arguments.output))
