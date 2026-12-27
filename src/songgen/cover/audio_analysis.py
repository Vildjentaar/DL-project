"""Decode a recording into a tempo map, lead notes and accompaniment harmony."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo, tick2second
import numpy as np
import onnxruntime as ort
from scipy.ndimage import median_filter
from scipy.signal import correlate, find_peaks, resample_poly, stft
import soundfile as sf

from .character import VOICINGS


AUDIO_RATE = 44100
PITCH_RATE = 22050
PITCH_HOP = 256
PITCH_OFFSET = 21
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TICKS = 480


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    velocity: int


def resample(samples, old_rate, new_rate):
    if old_rate == new_rate:
        return samples
    scale = gcd(old_rate, new_rate)
    return resample_poly(samples, new_rate // scale, old_rate // scale, axis=0).astype(np.float32)


def load_audio(path, ffmpeg=None):
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        if ffmpeg is None:
            raise ValueError("Audio decoder could not open the file. Supply a PCM WAV or an FFmpeg binary.") from error
        import subprocess

        decoded = subprocess.run([str(ffmpeg), "-v", "error", "-i", str(path), "-f", "f32le",
                                  "-ac", "2", "-ar", str(AUDIO_RATE), "pipe:1"],
                                 check=True, capture_output=True)
        samples = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, 2)
        rate = AUDIO_RATE
    if len(samples) < rate or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-4:
        raise ValueError("Expected at least one second of audible audio")
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)
    elif samples.shape[1] != 2:
        raise ValueError("Only mono and stereo audio are supported")
    return resample(samples, rate, AUDIO_RATE)


class PitchModel:
    """Spotify Basic Pitch ONNX inference with overlap trimming and note decoding."""

    def __init__(self, model: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])

    def activations(self, samples):
        audio = resample(samples.mean(axis=1), AUDIO_RATE, PITCH_RATE)
        audio = audio / max(0.035, float(np.max(np.abs(audio))))
        feature = self.model.get_inputs()[0]
        size = int(feature.shape[1])
        overlap = 30
        pad = overlap * PITCH_HOP // 2
        stride = size - 2 * pad
        padded = np.pad(audio, (pad, pad))
        frame_count = max(1, int(np.ceil(len(audio) / PITCH_HOP)))
        timeline = np.arange(frame_count)
        outputs = []
        positions = []
        for start in range(0, len(audio), stride):
            fragment = padded[start:start + size]
            fragment = np.pad(fragment, (0, size - len(fragment))).astype(np.float32)
            note, onset = self.model.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                                         {feature.name: fragment[None, :, None]})
            clean = (note[0, overlap//2:-overlap//2], onset[0, overlap//2:-overlap//2])
            frames = start / PITCH_HOP + np.arange(len(clean[0]))
            # The model window has a fractional frame stride. Avoid accumulating drift.
            keep = frames < (start + stride) / PITCH_HOP
            positions.append(frames[keep])
            outputs.append(tuple(value[keep] for value in clean))
        frame_times = np.concatenate(positions)
        predictions = (np.concatenate(values) for values in zip(*outputs))
        return tuple(np.stack([np.interp(timeline, frame_times, column) for column in value.T], axis=1)
                     for value in predictions)


def decode_notes(frames, onsets, *, monophonic=False):
    period = PITCH_HOP / PITCH_RATE
    output = []
    if monophonic:
        low, high = 45 - PITCH_OFFSET, 90 - PITCH_OFFSET
        local = frames[:, low:high + 1]
        state = np.arange(local.shape[1])
        jump = np.abs(state[:, None] - state)
        cost = np.where(jump == 0, 0.0, 0.48 + 0.026 * jump + 0.22 * (jump == 12))
        scores = np.log(np.maximum(local[0], 0.025))
        back = np.empty(local.shape, dtype=np.int16)
        for t in range(1, len(local)):
            options = scores[:, None] - cost
            back[t] = options.argmax(axis=0)
            scores = options.max(axis=0) + np.log(np.maximum(local[t], 0.025))
        path = np.empty(len(local), dtype=np.int16)
        path[-1] = scores.argmax()
        for t in range(len(path) - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        pitches = path + low
        active = local[np.arange(len(local)), path] > 0.27
        start = 0
        while start < len(path):
            if not active[start]:
                start += 1
                continue
            pitch = pitches[start]
            end = start + 1
            while end < len(path) and active[end] and pitches[end] == pitch:
                if end - start >= 8 and onsets[end, pitch] > 0.50 and onsets[end, pitch] >= onsets[end-1, pitch] \
                        and (end + 1 == len(path) or onsets[end, pitch] >= onsets[end+1, pitch]):
                    break
                end += 1
            if end - start >= 6:
                output.append(Note(start * period, end * period, int(pitch + PITCH_OFFSET),
                                   int(54 + 47 * frames[start:end, pitch].mean())))
            start = end
        return output

    for pitch, values in enumerate(frames.T):
        mask = values >= (0.34 if pitch > 19 else 0.30)
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
        for start, end in zip(starts, ends):
            if end - start >= 8:
                output.append(Note(start * period, end * period, pitch + PITCH_OFFSET,
                                   int(45 + 50 * values[start:end].mean())))
    return sorted(output, key=lambda n: (n.start, n.pitch))


def active_audio_bounds(samples, rate=AUDIO_RATE):
    """Return (first_active_s, last_active_s) where 50 ms frame RMS exceeds 4% of p90 song RMS."""
    hop = max(1, rate // 20)
    n = len(samples) // hop
    if n < 1:
        return 0.0, len(samples) / rate
    rms = np.sqrt(np.mean(samples[:n * hop].reshape(n, hop, -1) ** 2, axis=(1, 2)))
    p90 = float(np.quantile(rms, 0.90))
    threshold = max(1e-3, 0.04 * p90)
    active = np.flatnonzero(rms >= threshold)
    if not len(active):
        return 0.0, len(samples) / rate
    return float(active[0] * hop / rate), float(min(len(samples), (active[-1] + 1) * hop) / rate)


def clean_beat_sequence(beats):
    """Repair isolated 1-2 beat tracker glitches while preserving genuine tempo changes.

    Handles three isolated failure modes using a local surrounding beat-interval reference:
      1. Spurious split beat: two consecutive short IBIs (<0.68x local) summing to ~1.0x local,
         surrounded on both sides by normal local IBIs (protects genuine double-time transitions).
      2. Isolated missed beat: one ~2.0x local gap surrounded on both sides by normal local IBIs.
      3. Syncopation snap: a short/long outlier pair within 1..3 beats whose total span matches
         the local beat count and returns to local tempo immediately afterward.
    """
    arr = np.asarray(beats, dtype=float).tolist()
    repairs = []

    def local_ibi(ibis, lo_idx, hi_idx):
        ctx = [ibis[k] for k in range(max(0, lo_idx - 6), lo_idx)] + \
              [ibis[k] for k in range(hi_idx + 1, min(len(ibis), hi_idx + 7))]
        return float(np.median(ctx)) if ctx else float(np.median(ibis))

    # Pass 1: remove isolated spurious split beats (two short IBIs summing to ~1 local beat)
    changed = True
    while changed and len(arr) >= 5:
        changed = False
        ibis = np.diff(arr)
        for i in range(len(ibis) - 1):
            ref = local_ibi(ibis, i, i + 1)
            prev_ok = (i == 0) or (0.75 * ref <= ibis[i - 1] <= 1.25 * ref)
            next_ok = (i + 2 >= len(ibis)) or (0.75 * ref <= ibis[i + 2] <= 1.25 * ref)
            merged = ibis[i] + ibis[i + 1]
            if (prev_ok and next_ok and ibis[i] < 0.68 * ref and ibis[i + 1] < 0.68 * ref
                    and 0.78 * ref <= merged <= 1.25 * ref):
                removed = arr.pop(i + 1)
                repairs.append({"kind": "removed_split_beat", "time_s": round(removed, 3),
                                "merged_ibi_s": round(float(merged), 3), "local_ibi_s": round(ref, 3)})
                changed = True
                break

    # Pass 2: insert isolated missed beats (~2x local gap flanked by normal local beats)
    changed = True
    while changed and len(arr) >= 4:
        changed = False
        ibis = np.diff(arr)
        for i in range(len(ibis)):
            ref = local_ibi(ibis, i, i)
            prev_ok = (i == 0) or (0.75 * ref <= ibis[i - 1] <= 1.25 * ref)
            next_ok = (i + 1 >= len(ibis)) or (0.75 * ref <= ibis[i + 1] <= 1.25 * ref)
            if prev_ok and next_ok and 1.65 * ref <= ibis[i] <= 2.35 * ref:
                mid = 0.5 * (arr[i] + arr[i + 1])
                arr.insert(i + 1, mid)
                repairs.append({"kind": "inserted_missed_beat", "time_s": round(mid, 3),
                                "gap_s": round(float(ibis[i]), 3), "local_ibi_s": round(ref, 3)})
                changed = True
                break

    # Pass 3: smooth isolated syncopation snaps (compensating short/long outlier pair)
    ibis = np.diff(arr)
    i = 0
    while i < len(ibis) - 1:
        ref = local_ibi(ibis, i, i + 2)
        short = ibis[i] < 0.72 * ref
        long_ = ibis[i] > 1.28 * ref
        if short or long_:
            prev_ok = (i == 0) or (0.78 * ref <= ibis[i - 1] <= 1.22 * ref)
            fixed = False
            if prev_ok:
                for span in (2, 3, 4):
                    j = i + span - 1
                    if j >= len(ibis):
                        break
                    opp = (ibis[j] > 1.28 * ref) if short else (ibis[j] < 0.72 * ref)
                    after_ok = (j + 1 >= len(ibis)) or (0.78 * ref <= ibis[j + 1] <= 1.22 * ref)
                    total = arr[j + 1] - arr[i]
                    if opp and after_ok and abs(total - span * ref) <= 0.15 * span * ref:
                        before_pts = [round(arr[m], 3) for m in range(i + 1, j + 1)]
                        for step in range(1, span):
                            arr[i + step] = arr[i] + total * (step / span)
                        after_pts = [round(arr[m], 3) for m in range(i + 1, j + 1)]
                        repairs.append({"kind": "smoothed_syncopation_jitter",
                                        "start_s": round(arr[i], 3), "end_s": round(arr[j + 1], 3),
                                        "before_s": before_pts, "after_s": after_pts, "local_ibi_s": round(ref, 3)})
                        ibis = np.diff(arr)
                        i = j + 1
                        fixed = True
                        break
            if fixed:
                continue
        i += 1
    return np.asarray(arr, dtype=float), repairs


def beat_grid(samples, bpm=None, downbeat=None, checkpoint=None, *, return_info=False):
    length = len(samples) / AUDIO_RATE
    first_active, last_active = active_audio_bounds(samples, AUDIO_RATE)
    manual = bpm is not None
    if checkpoint is not None and bpm is None and downbeat is None:
        import torch
        from beat_this.inference import Audio2Beats

        model = Audio2Beats(checkpoint_path=str(checkpoint), device="cuda" if torch.cuda.is_available() else "cpu",
                            dbn=False)
        beats, bars = model(torch.from_numpy(samples), AUDIO_RATE)
        beats, bars = np.asarray(beats, dtype=float), np.asarray(bars, dtype=float)
        if len(beats) >= 8 and len(bars) >= 2:
            beats, repairs = clean_beat_sequence(beats)
            interval = float(np.median(np.diff(beats)))
            distances = np.diff([int(np.argmin(np.abs(beats - bar))) for bar in bars])
            if np.mean(distances == 4) >= 0.7 and 0.20 <= interval <= 2.0:
                first = int(np.argmin(np.abs(beats - bars[0]))) % 4
                beats = beats[first:]
                first_detected_downbeat = float(beats[0])
                # Only prepend a prefix bar if genuine pickup audio precedes the first downbeat
                # or if there is a near-complete intro bar (>=3.2 beats). Pure short leading silence stays unpadded.
                has_pickup_audio = first_active < first_detected_downbeat - 0.08
                has_full_intro_bar = first_detected_downbeat >= 3.2 * interval
                if first_detected_downbeat > 0.12 and (has_pickup_audio or has_full_intro_bar):
                    before = int(np.ceil(max(0.0, first_detected_downbeat - 0.12) / (4 * interval)))
                    prefix = beats[0] - interval * np.arange(4 * before, 0, -1)
                else:
                    before = 0
                    prefix = np.empty(0, dtype=float)
                # Extend suffix using the trailing local tempo only up to active audio end (+1 safety bar).
                tail_interval = float(np.median(np.diff(beats[-min(16, len(beats)):])))
                n_suffix = max(4, 4 + int(np.ceil(max(0.0, last_active - beats[-1]) / tail_interval)))
                suffix = beats[-1] + tail_interval * np.arange(1, n_suffix + 1)
                combined = np.concatenate((prefix, beats, suffix))
                info = {
                    "first_active_audio_s": round(first_active, 3),
                    "last_active_audio_s": round(last_active, 3),
                    "first_detected_downbeat_s": round(first_detected_downbeat, 3),
                    "leading_pickup_detected": bool(has_pickup_audio and before > 0 and not has_full_intro_bar),
                    "prefix_bars_added": before,
                    "beat_repairs": repairs,
                }
                if return_info:
                    return combined, "Beat This", "detected", info
                return combined, "Beat This", "detected"
    hop = 220
    _, times, spec = stft(samples.mean(axis=1), AUDIO_RATE, nperseg=2048, noverlap=2048-hop)
    magnitude = np.log1p(80 * np.abs(spec))
    flux = np.maximum(np.diff(magnitude, axis=1, prepend=magnitude[:, :1]), 0).mean(axis=0)
    flux -= np.minimum(median_filter(flux, size=19), flux)
    strength = float(flux.sum())
    if bpm is None:
        active = flux - flux.mean()
        periodicity = correlate(active, active, method="fft")[len(active)-1:]
        candidates = np.arange(round(0.28 * AUDIO_RATE / hop), min(len(periodicity)//3, round(1.05 * AUDIO_RATE/hop)))
        if len(candidates) and strength > 1e-5:
            score = periodicity[candidates] + 0.4 * periodicity[2 * candidates]
            score *= np.exp(-0.20 * np.log2(60 * AUDIO_RATE / (hop * candidates * 115)) ** 2)
            best = int(candidates[np.argmax(score)])
            # Fractional lag reduces drift across long excerpts.
            left, middle, right = periodicity[best-1:best+2]
            adjustment = 0.5 * (left-right) / (left - 2*middle + right) if left + right < 2*middle else 0
            bpm = 60 * AUDIO_RATE / (hop * (best + np.clip(adjustment, -0.5, 0.5)))
        else:
            bpm = 110
    step = 60 / bpm
    peaks, _ = find_peaks(flux, distance=max(1, round(0.12 * AUDIO_RATE/hop)))
    if downbeat is None and len(peaks) and strength > 1e-5:
        phases = np.linspace(0, step, 96, endpoint=False)
        phase_loss = ((times[peaks, None] - phases + step/2) % step) - step/2
        concentration = (np.exp(-0.5 * (phase_loss / 0.035)**2) * flux[peaks, None]).sum(0)
        downbeat = float(phases[concentration.argmax()])
    downbeat = downbeat or 0.0
    ticks = downbeat + step * np.arange(max(8, int(np.ceil((last_active-downbeat)/step))+6))
    info = {
        "first_active_audio_s": round(first_active, 3),
        "last_active_audio_s": round(last_active, 3),
        "first_detected_downbeat_s": round(float(downbeat), 3),
        "leading_pickup_detected": bool(first_active < float(downbeat) - 0.08),
        "prefix_bars_added": 0,
        "beat_repairs": [],
    }
    if return_info:
        return ticks, "tempo override" if manual else "spectral flux", "4/4 assumed", info
    return ticks, "tempo override" if manual else "spectral flux", "4/4 assumed"


def midi_beat_guide(path):
    midi = MidiFile(path)
    if midi.type == 2 or midi.ticks_per_beat < 1:
        raise ValueError("Expected a synchronous MIDI beat guide")
    # Measure musical extent from note events when present (ignore trailing empty end_of_track padding).
    last_note_tick = 0
    total_tick = 0
    for message in midi.merged_track:
        total_tick += message.time
        if message.type in ("note_on", "note_off"):
            last_note_tick = total_tick
    musical_end_tick = last_note_tick if last_note_tick > 0 else total_tick
    target_bars = max(1, (musical_end_tick + 4 * midi.ticks_per_beat - 1) // (4 * midi.ticks_per_beat))
    target_beats = target_bars * 4 + 1

    beat, tick, elapsed, tempo = 0, 0, 0.0, 500000
    beats = []
    for message in midi.merged_track:
        ending = tick + message.time
        while beat < target_beats and beat * midi.ticks_per_beat <= ending:
            beats.append(elapsed + tick2second(beat*midi.ticks_per_beat-tick, midi.ticks_per_beat, tempo))
            beat += 1
        elapsed += tick2second(message.time, midi.ticks_per_beat, tempo)
        tick = ending
        if message.type == "time_signature" and (message.numerator, message.denominator) != (4, 4):
            raise ValueError("The beat guide must use 4/4")
        if message.type == "set_tempo":
            tempo = message.tempo
    while len(beats) < target_beats:
        beats.append(elapsed + tick2second(beat*midi.ticks_per_beat-tick, midi.ticks_per_beat, tempo))
        beat += 1
    return np.asarray(beats[:target_beats]), "MIDI beat guide", "4/4 source map"


def infer_chords(accompaniment, beats, bars, *, bass_notes=None, mode="legacy"):
    if mode not in ("legacy", "bass_only", "bass_aware"):
        raise ValueError(f"Unsupported chord mode: {mode}")
    labels = [(root, label, notes) for root in range(12) for label, notes in
              ((k, VOICINGS[k]) for k in ("M", "m", "7", "m7", "M7", "sus4", "dim", "5"))]
    template = np.array([[int((p-root) % 12 in notes) for p in range(12)] for root, _, notes in labels])
    roots = np.array([root for root, _, _ in labels])
    is_sus = np.array([label == "sus4" for _, label, _ in labels], dtype=np.float32)
    emissions, activity = [], []
    bass_confs, bass_tops = [], []
    use_separate_bass = (mode != "legacy") and (bass_notes is not None)
    for slot in range(bars * 2):
        start, end = beats[slot * 2:slot * 2 + 3:2]
        slot_dur = max(1e-4, float(end - start))
        chroma, bass = np.zeros(12), np.zeros(12)
        for n in accompaniment:
            overlap = min(end, n.end) - max(start, n.start)
            if overlap > 0:
                chroma[n.pitch % 12] += overlap * n.velocity
                if not use_separate_bass and n.pitch < 55:
                    bass[n.pitch % 12] += overlap * n.velocity
        bass_dur = 0.0
        if use_separate_bass:
            for n in bass_notes:
                overlap = min(end, n.end) - max(start, n.start)
                if overlap > 0:
                    bass[n.pitch % 12] += overlap * n.velocity
                    bass_dur += overlap
            # Include dedicated bass evidence in harmonic chroma with moderate weight so sparse bass+lead slots work.
            chroma = chroma + 0.5 * bass
        else:
            for n in accompaniment:
                if n.pitch < 55:
                    overlap = min(end, n.end) - max(start, n.start)
                    if overlap > 0:
                        bass_dur += overlap
        strength = chroma.sum()
        chroma /= max(strength, 1e-6)
        bass_sum = float(bass.sum())
        bass_norm = bass / max(bass_sum, 1e-6)
        missing = template @ (chroma < 0.065)
        if mode == "legacy":
            emissions.append(2.2 * (template @ chroma) + 0.80 * bass_norm[roots] - 0.16 * missing)
            activity.append(strength > 8 and np.count_nonzero(chroma >= .08) >= 2)
            bass_confs.append(0.0)
            bass_tops.append(-1)
        else:
            # Sustained, coherent bass supports the root; brief passing bass or mixed notes get attenuated.
            dominance = float(bass_norm.max()) if bass_sum > 0 else 0.0
            coverage = min(1.0, bass_dur / (0.45 * slot_dur))
            bass_conf = coverage * dominance if bass_sum > 6.0 else 0.0
            bass_in_chord = template @ bass_norm
            # Root support scales with bass coherence; inversions still get chord-tone credit so C/E stays C:M.
            score = (
                2.2 * (template @ chroma)
                + (0.35 + 0.75 * bass_conf) * bass_norm[roots]
                + 0.25 * bass_conf * bass_in_chord
                - 0.16 * missing
                - 0.08 * is_sus
            )
            emissions.append(score)
            activity.append(strength > 8 and np.count_nonzero(chroma >= .08) >= 2)
            bass_confs.append(bass_conf)
            bass_tops.append(int(np.argmax(bass_norm)) if bass_conf >= 0.45 else -1)

    same_label_diff = np.arange(len(labels))[:, None] != np.arange(len(labels))
    root_diff = roots[:, None] != roots
    base_transition = 0.19 * root_diff + 0.06 * same_label_diff
    history = []
    running = emissions[0]
    for slot in range(1, len(emissions)):
        if mode == "bass_aware":
            prev_top, cur_top = bass_tops[slot - 1], bass_tops[slot]
            if prev_top >= 0 and cur_top >= 0 and cur_top != prev_top and bass_confs[slot] >= 0.50:
                # Confident bass root change: allow genuine fast chord changes without sus4 hysteresis.
                transition = 0.06 * root_diff + 0.05 * same_label_diff
            else:
                # Steady bass or uncertain bass: gently suppress single-slot quality/root chatter.
                transition = 0.22 * root_diff + 0.12 * same_label_diff
        else:
            transition = base_transition
        scores = running[:, None] - transition
        history.append(scores.argmax(axis=0))
        running = emissions[slot] + scores.max(axis=0)
    state = int(running.argmax())
    path = [state]
    for previous in reversed(history):
        state = int(previous[state])
        path.append(state)
    return [f"{NAMES[labels[i][0]]}:{labels[i][1]}" if active else "N"
            for i, active in zip(reversed(path), activity)]


def source_midi(lead, accompaniment, beats, bars, markers):
    midi = MidiFile(ticks_per_beat=TICKS)
    conductor = midi.add_track("conductor")
    conductor.append(MetaMessage("time_signature", numerator=4, denominator=4))
    clock = 0
    previous = None
    for beat in range(bars * 4):
        speed = int(np.clip(round(1_000_000 * (beats[beat+1]-beats[beat])), 200_000, 2_000_000))
        tick = beat * TICKS
        if speed != previous:
            conductor.append(MetaMessage("set_tempo", tempo=speed, time=tick-clock))
            previous, clock = speed, tick
        if beat % 2 == 0 and (beat == 0 or markers[beat//2] != markers[beat//2-1]):
            conductor.append(MetaMessage("marker", text=markers[beat//2], time=tick-clock))
            clock = tick
    for name, channel, program, notes in (("melody", 2, 0, lead), ("source harmony", 3, 0, accompaniment)):
        track = midi.add_track(name)
        track.append(Message("program_change", channel=channel, program=program))
        events = []
        for note in notes:
            if note.end <= beats[0] or note.start >= beats[bars*4]:
                continue
            t = np.interp([note.start, note.end], beats[:bars*4+1], np.arange(bars*4+1) * TICKS)
            start, finish = map(lambda v: int(round(v)), t)
            if finish > start:
                events.extend(((start, True, note.pitch, note.velocity), (finish, False, note.pitch, 0)))
        clock = 0
        for tick, active, pitch, velocity in sorted(events):
            track.append(Message("note_on" if active else "note_off", channel=channel,
                                 note=pitch, velocity=velocity, time=tick-clock))
            clock = tick
    return midi
