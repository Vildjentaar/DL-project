"""Audit paired bass/guitar scores and fit a held-out conditional rhythm baseline."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import guitarpro
import numpy as np
import soundfile as sf


def beat_onsets(measure):
    start = measure.start
    # Audit a 4/4 sixteenth-note grid without passing aligned pickup beats to later bars.
    return {min(15, round((beat.start-start)/240)) for voice in measure.voices for beat in voice.beats
            if beat.start is not None and start <= beat.start < start+3840 and beat.notes}


def bass_pairs(path):
    stats, seen = Counter(), set()
    folds = [[], []]
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".gp5"):
                continue
            stats["gp5_files"] += 1
            try:
                song = guitarpro.parse(BytesIO(archive.read(name)))
            except (guitarpro.GPException, ValueError, IndexError, EOFError):
                stats["parse_errors"] += 1
                continue
            guitar = next((track for track in song.tracks if len(track.strings) == 6), None)
            bass = next((track for track in song.tracks if len(track.strings) == 4), None)
            if guitar is None or bass is None:
                continue
            rows = []
            for gt, bt in zip(guitar.measures, bass.measures):
                meter = gt.header.timeSignature
                if meter.numerator != 4 or meter.denominator.value != 4:
                    continue
                g, b = beat_onsets(gt), beat_onsets(bt)
                if g and b:
                    rows.append([(step in g, (step-1) in g, step in b) for step in range(16)])
            if not rows:
                continue
            rows = np.asarray(rows, dtype=np.uint8)
            identity = sha256(rows.tobytes()).digest()
            if identity in seen:
                stats["duplicate_rhythm_pairs"] += 1
                continue
            seen.add(identity)
            folds[int(identity[0] < 52)].append(rows)
    train, test = map(np.concatenate, folds)
    phase = np.broadcast_to(np.arange(16), train.shape[:2])
    context = train[..., 0]+2*train[..., 1]
    pos = np.ones((16, 4))
    count = np.full((16, 4), 2.0)
    np.add.at(pos, (phase, context), train[..., 2])
    np.add.at(count, (phase, context), 1)
    conditional, plain = pos/count, pos.sum(axis=1)/count.sum(axis=1)
    hits = test[..., 2]
    phase = np.broadcast_to(np.arange(16), hits.shape)
    context = test[..., 0]+2*test[..., 1]
    def loss(probs):
        return float(-np.mean(hits*np.log(probs)+(1-hits)*np.log1p(-probs)))
    return {**stats, "training_scores": len(folds[0]), "test_scores": len(folds[1]),
            "training_bars": len(train), "test_bars": len(test),
            "phase_only_bce": loss(plain[phase]), "guitar_conditioned_bce": loss(conditional[phase, context]),
            "attack_table": conditional.tolist()}


def gaps(path):
    paired, missing, seconds = Counter(), Counter(), Counter()
    with (path/"gaps_metadata_with_splits.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            split = row["split"]
            wav, midi = path/row["audio_path"], path/row["midi_path"]
            if wav.is_file() and midi.is_file():
                try:
                    seconds[split] += sf.info(wav).duration
                except sf.LibsndfileError:
                    missing[split] += 1
                    continue
                paired[split] += 1
            else:
                missing[split] += 1
    return {"usable_pairs": dict(paired), "missing_or_unreadable": dict(missing), "audio_seconds": dict(seconds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bass_archive", "gaps_folder", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = {"bass_tabs": bass_pairs(args.bass_archive), "gaps": gaps(args.gaps_folder)}
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({**report, "bass_tabs": {k:v for k,v in report["bass_tabs"].items() if k != "attack_table"}},
                     indent=2))


if __name__ == "__main__":
    main()
