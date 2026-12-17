"""Separate two releases and compare vocals, harmony and arrangement on their beat grids."""

import argparse
import json
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch

from songgen.cover.audio_analysis import AUDIO_RATE, PitchModel, beat_grid, decode_notes, load_audio
from songgen.cover.cover_song import separate_sources


def rms(signal):
    return float(np.sqrt(np.mean(np.square(signal), dtype=np.float64))) if signal.size else 0.0


def db(level):
    return round(20 * np.log10(max(level, 1e-6)), 2)


def chroma(notes, beats, *, bass=False):
    result = np.zeros((len(beats)-1, 12))
    for note in notes:
        if bass and note.pitch > 58:
            continue
        first = max(0, np.searchsorted(beats, note.start, side="right")-1)
        last = min(len(result), np.searchsorted(beats, note.end))
        for i in range(first, last):
            amount = max(0, min(beats[i+1], note.end)-max(beats[i], note.start))
            result[i, note.pitch % 12] += amount * (1.0 if bass else 0.8)
    return result


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


def align(source, target):
    """Ordered beat alignment with insertions, deletions and a possible global transpose."""
    rows, columns = len(source), len(target)
    best = None
    for transpose in range(12):
        similarity = source @ np.roll(target, -transpose, axis=1).T
        scores = np.zeros((rows+1, columns+1))
        scores[:, 0] = -0.39*np.arange(rows+1)
        scores[0, :] = -0.39*np.arange(columns+1)
        moves = np.zeros(scores.shape, dtype=np.uint8)
        moves[1:, 0] = 1
        moves[0, 1:] = 2
        for i in range(1, rows+1):
            for j in range(1, columns+1):
                choices = (scores[i-1, j-1] + similarity[i-1, j-1] - 0.40,
                           scores[i-1, j] - 0.39, scores[i, j-1] - 0.39)
                move = max(range(3), key=choices.__getitem__)
                scores[i, j] = choices[move]
                moves[i, j] = move
        if best is None or scores[-1, -1] > best[0]:
            pairs = []
            i, j = rows, columns
            while i or j:
                move = moves[i, j]
                if move == 0:
                    pairs.append((i-1, j-1, round(float(similarity[i-1, j-1]), 3)))
                i -= int(move != 2)
                j -= int(move != 1)
            best = (float(scores[-1, -1]), transpose, list(reversed(pairs)))
    return best


def analyze(path, destination, models, grid=None):
    destination.mkdir(parents=True, exist_ok=True)
    mix = load_audio(path, get_ffmpeg_exe())
    names = ("vocals", "bass", "drums", "other")
    if all((destination / f"{name}.wav").exists() for name in names):
        stems = {name: sf.read(destination / f"{name}.wav", dtype="float32")[0] for name in names}
    else:
        stems = separate_sources(mix, models / "955717e8-8726e21a.th")
        for name, stem in stems.items():
            sf.write(destination / f"{name}.wav", stem, AUDIO_RATE, subtype="FLOAT")
    beats, tracker, meter = beat_grid(mix, *grid, checkpoint=models / "small0.ckpt") if grid else (
        beat_grid(mix, checkpoint=models / "small0.ckpt"))
    pitch = PitchModel(models / "basic_pitch.onnx")
    vocal = decode_notes(*pitch.activations(stems["vocals"]), monophonic=True)
    bass = decode_notes(*pitch.activations(stems["bass"]))
    harmony = decode_notes(*pitch.activations(stems["other"]))
    from songgen.cover.audio_analysis import infer_chords
    bars = min((len(beats)-1)//4, (np.count_nonzero(beats < len(mix)/AUDIO_RATE)+3)//4)
    beats = beats[:bars*4+1]
    chord_estimates = infer_chords(bass+harmony, beats, bars)
    harmonic_pc = chroma(bass, beats, bass=True) + chroma(harmony, beats)
    vocal_pc = chroma(vocal, beats)
    beats = np.asarray(beats)
    cuts = np.clip(np.rint(beats * AUDIO_RATE).astype(int), 0, len(mix))
    backing = stems["bass"] + stems["drums"] + stems["other"]
    others_high = sosfilt(butter(2, [700, 4200], fs=AUDIO_RATE, btype="bandpass", output="sos"),
                          stems["other"], axis=0)
    windows = [(stems["vocals"][start:start+4410], backing[start:start+4410])
               for start in range(0, len(mix)-4410, 2205)]
    levels = np.array([(rms(v), rms(b)) for v, b in windows])
    voice_active = levels[:, 0] >= np.quantile(levels[:, 0], 0.90) * 0.31
    per_bar = []
    for bar in range(bars):
        left, right = cuts[4*bar], cuts[4*bar+4]
        block = stems["other"][left:right]
        stereo_ratio = rms(block[:, 0]-block[:, 1]) / max(rms(block[:, 0]+block[:, 1]), 1e-6)
        per_bar.append({
            "bar": bar+1, "seconds": round(float(beats[4*bar]), 3),
            "mix_dbfs": db(rms(mix[left:right])), "other_side_mid_db": db(stereo_ratio),
            "other_700_4200_dbfs": db(rms(others_high[left:right])),
            "vocals_dbfs": db(rms(stems["vocals"][left:right])),
            "bass_dbfs": db(rms(stems["bass"][left:right])),
            "drums_dbfs": db(rms(stems["drums"][left:right])),
        })
    metadata = {
        "duration": len(mix)/AUDIO_RATE, "grid_bpm": round(60/np.median(np.diff(beats)), 2),
        "tracker": tracker, "meter": meter, "bars": per_bar, "chords": chord_estimates,
        "vocal_midi_notes": len(vocal), "beat_times": beats.tolist(),
        "active_vocal_backing_db": {str(q): db(np.quantile(levels[voice_active, 1]
                                                          / levels[voice_active, 0], q))
                                    for q in (0.5, 0.9)},
        "vocal_events": [[n.start, n.end, n.pitch] for n in vocal],
    }
    return metadata, unit(harmonic_pc), unit(vocal_pc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("original", "cover", "models", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--original-grid", type=float, nargs=2, metavar=("BPM", "DOWNBEAT"))
    parser.add_argument("--cover-grid", type=float, nargs=2, metavar=("BPM", "DOWNBEAT"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    original, oh, ov = analyze(args.original, args.output / "original", args.models, args.original_grid)
    cover, ch, cv = analyze(args.cover, args.output / "reference", args.models, args.cover_grid)
    score, transpose, pairs = align(np.concatenate((oh, ov * 0.6), axis=1),
                                    np.concatenate((ch, cv * 0.6), axis=1))
    result = {"original": original, "reference": cover,
              "alignment": {"score": score, "cover_transpose_pitch_classes": transpose,
                            "beats": pairs}}
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
