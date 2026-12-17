"""Write reproducible blind MIDI/WAV pairs and a separate answer key."""

import argparse
import csv
from math import ceil
from pathlib import Path
import random
import subprocess
import wave

from mido import MidiFile, tempo2bpm
import numpy as np
import torch

from songgen.cover.band_cover import events, load_planner, select_lead, write_cover
from songgen.cover.pilot_data import read_parts
from songgen.cover.prototype import write_midi


def render_audio(synth, font, midi):
    wav = midi.with_suffix(".wav")
    subprocess.run([str(synth), "-ni", "-F", str(wav), "-T", "wav", "-r", "24000",
                    "-g", "0.65", str(font), str(midi)], check=True, stdout=subprocess.DEVNULL)
    with wave.open(str(wav), "rb") as source:
        params = source.getparams()
        if params.sampwidth != 2:
            raise ValueError("Expected 16-bit PCM")
        samples = np.frombuffer(source.readframes(params.nframes), dtype="<i2").astype(np.float64)
    if np.abs(samples).max() < 10:
        raise ValueError(f"Silent render: {midi}")
    gain = min(2600 / np.sqrt(np.mean(samples ** 2)), 31000 / np.abs(samples).max())
    with wave.open(str(wav), "wb") as destination:
        destination.setparams(params)
        destination.writeframes(np.round(samples * gain).astype("<i2").tobytes())


def synthetic_lead():
    """An original eight-bar riff with repeated and sparse measures."""
    shapes = (
        ((0, 64, 3), (4, 67, 2), (7, 69, 1), (8, 71, 4), (12, 67, 3)),
        ((0, 64, 6), (8, 67, 2), (10, 69, 2), (12, 74, 3)),
        ((0, 72, 3), (4, 76, 3), (8, 79, 3), (12, 76, 3)),
        ((0, 74, 4), (6, 69, 2), (8, 67, 3), (12, 66, 3)),
        ((0, 64, 3), (4, 67, 2), (7, 69, 1), (8, 71, 4), (12, 67, 3)),
        ((0, 76, 4), (6, 74, 2), (8, 71, 4), (12, 69, 3)),
        ((0, 72, 5), (6, 67, 2), (8, 74, 6)),
        ((0, 71, 4), (5, 67, 2), (8, 64, 8)),
    )
    return [(bar * 16 + pos, pitch, duration) for bar, shape in enumerate(shapes) for pos, pitch, duration in shape]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Original 4/4 MIDI written for the project")
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("--synth", required=True, type=Path)
    parser.add_argument("--soundfont", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=631)
    args = parser.parse_args()
    torch.set_num_threads(2)
    melody = select_lead(args.reference, None)
    tempo = next((round(tempo2bpm(msg.tempo)) for msg in MidiFile(args.reference).merged_track
                  if msg.type == "set_tempo"), 120)
    sources = [(melody, tempo), (synthetic_lead(), 124)]
    models = {"v1": load_planner(args.v1), "v2": load_planner(args.v2)}
    rng = random.Random(args.seed)
    pairs = []
    for index, (notes, bpm) in enumerate(sources, 1):
        folder = args.out / f"melodi_{index}"
        folder.mkdir(parents=True, exist_ok=True)
        bars = ceil(max(pos + duration for pos, _, duration in notes) / 16)
        reference = folder / "giris.mid"
        write_midi(reference, {"lead": [events(*note) for note in notes]}, bpm, bars=bars)
        render_audio(args.synth, args.soundfont, reference)
        comparisons = (
            ("surum_rock", [("v1", "rock"), ("v2", "rock")]),
            ("surum_metal", [("v1", "metal"), ("v2", "metal")]),
            ("tarz", [("v2", "rock"), ("v2", "metal")]),
        )
        for kind, versions in comparisons:
            rng.shuffle(versions)
            for letter, (version, style) in zip("AB", versions):
                midi = folder / f"{kind}_{letter}.mid"
                write_cover(midi, models[version], notes, bars, bpm, style)
                parts = read_parts(midi.read_bytes())
                leads = [sorted(part) for key, part in parts.items() if key[-1] == "lead"]
                if leads != [sorted(notes)] or {key[-1] for key in parts} != {"lead", "bass", "rhythm", "drums"}:
                    raise ValueError(f"Unexpected MIDI output: {midi}")
                render_audio(args.synth, args.soundfont, midi)
                pairs.append([index, kind, letter, version, style])
    with (args.out.parent / "KOD_ANAHTARI.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["melodi", "karsilastirma", "dosya", "surum", "tarz"])
        writer.writerows(pairs)


if __name__ == "__main__":
    main()
