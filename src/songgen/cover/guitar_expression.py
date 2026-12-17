"""Learn and apply timing and accent shapes from recorded guitar performances."""

from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from mido import MidiFile
import numpy as np


def performance_features(starts, pitches):
    starts = np.asarray(starts)
    pitches = np.asarray(pitches)
    gaps = np.diff(starts)
    previous = np.r_[0.45, gaps]
    following = np.r_[gaps, 0.45]
    before_pitch = np.r_[0, np.diff(pitches)]
    after_pitch = np.r_[np.diff(pitches), 0]
    return np.column_stack((
        np.clip(np.log1p(previous * 8), 0, 3.5),
        np.clip(np.log1p(following * 8), 0, 3.5),
        np.clip(before_pitch / 12, -1.5, 1.5),
        np.clip(after_pitch / 12, -1.5, 1.5),
        np.clip((pitches - 58) / 18, -1.5, 1.5),
        np.abs(before_pitch) < 1,
        np.abs(after_pitch) < 1,
        previous >= 0.6,
        following >= 0.6,
    )).astype(np.float32)


def take_rows(midi):
    playing = defaultdict(list)
    attacks = []
    time = 0.0
    for message in midi:
        time += message.time
        if message.type == "note_on" and message.velocity:
            playing[message.channel, message.note].append((time, message.velocity))
        elif message.type in {"note_off", "note_on"} and playing[message.channel, message.note]:
            start, velocity = playing[message.channel, message.note].pop(0)
            if time-start >= 0.06 and velocity >= 20:
                attacks.append((start, message.note, time-start, velocity))
    # Collapse chord attacks to one gesture, keeping the closest audible lead string.
    gestures = []
    for attack in sorted(attacks):
        if gestures and attack[0] - gestures[-1][0] < 0.045:
            if attack[1] > gestures[-1][1]:
                gestures[-1] = (gestures[-1][0], *attack[1:])
        else:
            gestures.append(attack)
    if len(gestures) < 8:
        raise ValueError("Too few guitar attacks to estimate expression")
    starts, pitches, lengths, velocities = np.asarray(gestures).T
    following = np.r_[np.diff(starts), 0.45]
    gate = np.clip(lengths / np.maximum(following, 0.07), 0.13, 1.15)
    accents = np.clip((velocities - np.median(velocities)) / 20, -1.3, 1.3)
    return performance_features(starts, pitches), np.column_stack((gate, accents)).astype(np.float32)


def design(inputs):
    return np.column_stack((np.ones(len(inputs)), inputs, inputs**2))


def contextual_design(inputs):
    basic = design(inputs)
    previous_gap, next_gap, approach, departure = inputs[:, :4].T
    return np.column_stack((basic, previous_gap*next_gap, approach*departure,
                            previous_gap*np.abs(approach), next_gap*np.abs(departure),
                            next_gap*inputs[:, 6], previous_gap*inputs[:, 5],
                            np.r_[0, previous_gap[:-1]], np.r_[next_gap[1:], 0]))


def fit_takes(takes, transform, strength):
    x = np.concatenate([transform(inputs) for inputs, _ in takes])
    y = np.concatenate([target for _, target in takes])
    penalty = np.eye(x.shape[1])*strength
    penalty[0, 0] = 0
    return np.linalg.solve(x.T@x+penalty, x.T@y)


def prediction_for_takes(takes, transform, coefficients):
    prediction = np.concatenate([transform(inputs)@coefficients for inputs, _ in takes])
    prediction[:, 0] = np.clip(prediction[:, 0], 0.13, 1.15)
    return prediction


def train(archive, output):
    with ZipFile(archive) as dataset:
        takes = [(Path(name).stem, take_rows(MidiFile(file=BytesIO(dataset.read(name)))))
                 for name in sorted(dataset.namelist()) if name.endswith(".mid")]
    # Hold out whole recordings before fitting or normalizing.
    holdout_ids = {"midi_03", "midi_06", "midi_09", "midi_12"}
    fit = [rows for name, rows in takes if name not in holdout_ids]
    test = [rows for name, rows in takes if name in holdout_ids]
    y = np.concatenate([target for _, target in fit])
    yt = np.concatenate([target for _, target in test])
    candidates = [(design, 4), *((contextual_design, strength) for strength in (2, 8, 32, 96))]
    validation = []
    for transform, strength in candidates:
        errors = []
        for i, (inputs, target) in enumerate(fit):
            weights = fit_takes(fit[:i]+fit[i+1:], transform, strength)
            predicted = prediction_for_takes([(inputs, target)], transform, weights)
            errors.append(float(np.mean(np.abs(predicted[:, 0]-target[:, 0]))))
        validation.append(float(np.mean(errors)))
    chosen = int(np.argmin(validation))
    transform, strength = candidates[chosen]
    coefficients = fit_takes(fit, transform, strength)
    predicted = prediction_for_takes(test, transform, coefficients)
    mae = np.mean(np.abs(predicted-yt), axis=0)
    previous = prediction_for_takes(test, design, fit_takes(fit, design, 4))
    baseline = np.mean(np.abs(yt-np.median(y, axis=0)), axis=0)
    report = {
        "dataset": "Guitar-TECHS P3 music",
        "source": "https://zenodo.org/records/14963133",
        "training_takes": len(fit), "test_takes": len(test),
        "training_attacks": len(y), "test_attacks": len(yt),
        "test_mae": dict(zip(("gate", "accent"), mae.tolist())),
        "constant_mae": dict(zip(("gate", "accent"), baseline.tolist())),
        "previous_gate_mae": float(np.mean(np.abs(previous[:, 0]-yt[:, 0]))),
        "validation_gate_mae": validation[chosen],
        "context_features": transform is contextual_design,
        "ridge_strength": strength,
        "enabled": (mae < baseline).tolist(),
        "coefficients": coefficients.tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def apply_expression(model, phrase, seconds_per_step):
    starts, _, pitches, _ = np.asarray(phrase).T
    transform = contextual_design if model.get("context_features") else design
    prediction = transform(performance_features(starts*seconds_per_step, pitches)) @ model["coefficients"]
    shaped = []
    for i, ((start, end, pitch, velocity), (gate, accent)) in enumerate(zip(phrase, prediction)):
        available = phrase[i+1][0] - start if i+1 < len(phrase) else end-start
        if model["enabled"][0]:
            gate = np.clip(gate, 0.30, 1.0)
            learned_end = start + max(1, round(available*gate))
            end = min(start+available, round(0.45*end + 0.55*learned_end))
        if model["enabled"][1]:
            velocity = int(np.clip(velocity + 14*np.clip(accent, -1, 1), 50, 105))
        shaped.append((start, end, pitch, velocity))
    return shaped


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    print(json.dumps({k: v for k, v in train(arguments.archive, arguments.output).items()
                      if k != "coefficients"}, indent=2))
