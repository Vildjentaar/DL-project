"""Fit vibrato depth and speed to direct electric guitar recordings."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from mido import MidiFile
import numpy as np
from scipy.signal import correlate, periodogram, resample_poly
import soundfile as sf


def read_vibrato(path):
    file = "P1_techniques"
    with ZipFile(path) as archive:
        midi = MidiFile(file=BytesIO(archive.read(f"{file}/midi/midi_Vibrato.mid")))
        wav, rate = sf.read(BytesIO(archive.read(f"{file}/audio/directinput/directinput_Vibrato.wav")),
                            dtype="float32", always_2d=True)
    attacks = []
    elapsed = 0.0
    for message in midi:
        elapsed += message.time
        if message.type == "note_on" and message.velocity >= 35:
            if not attacks or elapsed-attacks[-1][0] > 0.30:
                attacks.append((elapsed, message.note))
    for (start, pitch), (end, _) in zip(attacks, attacks[1:]):
        if end-start < 2:
            continue
        sample = wav[round((start+0.28)*rate):round((start+1.88)*rate)]
        if len(sample) < rate or np.max(np.abs(sample)) < 0.001:
            continue
        channel = np.argmax(np.mean(sample**2, axis=0))
        yield start, pitch, resample_poly(sample[:, channel], 1, 4), rate/4


def measure(sample, rate, pitch):
    base = 440*2**((pitch-69)/12)
    period = rate/base
    low, high = max(2, round(period*0.91)), round(period*1.10)
    hop, size = round(rate*0.010), round(rate*0.055)
    positions, cents = [], []
    for start in range(0, len(sample)-size, hop):
        frame = sample[start:start+size].astype(float)
        frame -= frame.mean()
        correlation = correlate(frame, frame, method="fft")[size-1:]
        peak = low + np.argmax(correlation[low:high+1])
        if not low < peak < high or correlation[peak] < 0.58*correlation[0] or correlation[0] < 1e-6:
            continue
        a, b, c = correlation[peak-1:peak+2]
        delta = 0.5*(a-c)/(a-2*b+c)
        positions.append(start)
        cents.append(1200*np.log2(period/(peak+delta)))
    if len(cents) < 85:
        return None
    estimate = np.interp(np.arange(positions[0], positions[-1]+1, hop), positions, cents)
    freqs, power = periodogram(estimate, fs=rate/hop, window="hann", detrend="linear", nfft=512)
    band = (freqs >= 3) & (freqs <= 9)
    rate_hz = float(freqs[band][np.argmax(power[band])])
    depth = float(np.std(estimate)*np.sqrt(2))
    if not 7 <= depth <= 75 or power[band].sum() < 0.42*power.sum():
        return None
    return rate_hz, depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    training, heldout = [], []
    for start, pitch, sample, rate in read_vibrato(args.archive):
        result = measure(sample, rate, pitch)
        if result is not None:
            group = int.from_bytes(sha256(str(pitch).encode()).digest()[:2], "big") % 4
            (heldout if group == 0 else training).append(result)
    if min(len(training), len(heldout)) < 5:
        raise ValueError(f"Too few clear vibrato takes: fit={len(training)}, heldout={len(heldout)}")
    fit = np.median(training, axis=0)
    test = np.asarray(heldout)
    error = np.mean(np.abs(test-fit), axis=0)
    baseline = np.mean(np.abs(test-[4.3, 10.25]), axis=0)
    report = {"source": "Guitar-TECHS P1 Vibrato direct input", "train_takes": len(training),
              "heldout_takes": len(heldout), "rate_hz": float(fit[0]), "depth_cents": float(fit[1]),
              "heldout_mae_hz_cents": error.tolist(), "fixed_heldout_mae_hz_cents": baseline.tolist(),
              "enabled": (error < baseline).tolist()}
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
