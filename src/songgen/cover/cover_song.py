"""Produce a rock or metal arrangement from MIDI, WAV or MP3."""

import argparse
from hashlib import file_digest
import json
from math import ceil
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np
import torch

from .audio_analysis import (AUDIO_RATE, PitchModel, beat_grid, decode_notes, infer_chords,
                             load_audio, midi_beat_guide, source_midi)
from .band_cover import load_planner, select_lead_key, write_character_cover
from .band_plan import monophonic
from .character import activity_profile, load_character_adapter
from .performance import render_mix
from .pilot_data import read_parts


def separate_sources(audio, checkpoint):
    # Only the known published model is accepted by this pickle-based upstream loader.
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if checkpoint.name != "955717e8-8726e21a.th" or digest != "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4":
        raise ValueError("Expected the official Hybrid Transformer Demucs checkpoint with its published hash")
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("955717e8", repo=checkpoint.parent).to(device).eval()
    if model.samplerate != AUDIO_RATE:
        raise ValueError("The checkpoint does not use the expected sample rate")
    waveform = torch.from_numpy(audio.T.copy())
    mono = waveform.mean(0)
    center, scale = mono.mean(), mono.std().clamp_min(1e-6)
    with torch.inference_mode():
        tracks = apply_model(model, ((waveform-center)/scale)[None], device=device,
                             shifts=0, split=True, overlap=0.25, progress=True)[0]
    return {name: (samples.cpu().numpy().T * float(scale) + float(center) / len(tracks)).astype(np.float32)
            for name, samples in zip(model.sources, tracks)}


def audio_activity(samples, beats, bars):
    energy = []
    for i in range(bars * 2):
        begin = max(0, round(beats[2*i] * AUDIO_RATE))
        end = max(begin+1, round(beats[2*i+2] * AUDIO_RATE))
        excerpt = samples[begin:end]
        energy.append(float(np.sqrt(np.mean(excerpt**2))) if excerpt.size else 0)
    scale = max(float(np.quantile(energy, 0.9)), 0.015)
    level = np.clip(0.42 * np.sqrt(np.asarray(energy) / scale), 0, 0.64)
    return activity_profile(level)


def pitched_duration(notes):
    return sum(n.end-n.start for n in notes)


def reject_vocal_bleed(notes, isolated_vocal):
    """Ignore weak pitched leakage that would occupy real gaps between vocal phrases."""
    if len(notes) < 8:
        return notes
    energy = np.mean(np.square(isolated_vocal), axis=1, dtype=np.float64)
    cumulative = np.r_[0.0, np.cumsum(energy)]
    start = np.clip([round(note.start*AUDIO_RATE) for note in notes], 0, len(energy))
    end = np.clip([round(note.end*AUDIO_RATE) for note in notes], start, len(energy))
    rms = np.sqrt(np.maximum(0, cumulative[end]-cumulative[start]) / np.maximum(1, end-start))
    cutoff = min(0.025, 0.22*float(np.quantile(rms, 0.80)))
    keep = [note for note, level in zip(notes, rms) if level >= cutoff]
    return keep if len(keep) >= 3 else notes


def from_audio(args):
    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        except ImportError:
            pass
    audio = load_audio(args.input, ffmpeg)
    if args.pitch_model is None:
        raise ValueError("Audio input requires the Basic Pitch ONNX model")
    if args.bpm is not None and not 30 <= args.bpm <= 300:
        raise ValueError("Tempo must be 30–300 BPM")
    if args.downbeat is not None and not 0 <= args.downbeat < len(audio) / AUDIO_RATE:
        raise ValueError("The first downbeat must be inside the audio")
    pitch = PitchModel(args.pitch_model)
    source_stems = separate_sources(audio, args.separator_model) if args.separator_model else {}
    provided = load_audio(args.lead_stem, ffmpeg) if args.lead_stem else None
    if provided is not None:
        aligned = np.zeros_like(audio)
        length = min(len(provided), len(audio))
        aligned[:length] = provided[:length]
        provided = aligned
    candidates = {"mix": audio}
    if source_stems:
        candidates.update(vocals=source_stems["vocals"], other=source_stems["other"])
    if provided is not None:
        candidates["provided"] = provided

    lead_mode = "provided" if provided is not None else args.lead
    if lead_mode == "auto":
        lead_mode = "vocals" if source_stems else "mix"
    if lead_mode not in candidates:
        raise ValueError(f"Lead {lead_mode} requires the separator model or an isolated lead file")
    notes = decode_notes(*pitch.activations(candidates[lead_mode]), monophonic=True)
    if args.lead == "auto" and provided is None and lead_mode == "vocals":
        vocal_rms = np.sqrt(np.mean(candidates["vocals"]**2))
        full_rms = max(1e-6, np.sqrt(np.mean(audio**2)))
        if vocal_rms / full_rms < 0.09 or pitched_duration(notes) < 0.12 * len(audio) / AUDIO_RATE:
            lead_mode = "other"
            notes = decode_notes(*pitch.activations(candidates["other"]), monophonic=True)
    if len(notes) < 3:
        raise ValueError("Could not transcribe a stable melody. Supply a cleaner isolated lead or a MIDI file.")
    raw_lead_count = len(notes)
    if lead_mode == "vocals" or (lead_mode == "provided" and not args.synth_lead):
        notes = reject_vocal_bleed(notes, candidates[lead_mode])
    if provided is not None:
        harmonic_audio = audio - provided if args.subtract_lead else audio
        harmonic_notes = decode_notes(*pitch.activations(harmonic_audio))
    elif source_stems:
        harmonic_audio = source_stems["bass"] + source_stems["other"]
        harmonic_notes = decode_notes(*pitch.activations(harmonic_audio))
    else:
        harmonic_notes = decode_notes(*pitch.activations(audio))
    if args.beat_guide is not None:
        beats, tracker, meter = midi_beat_guide(args.beat_guide)
    else:
        beats, tracker, meter = beat_grid(audio, args.bpm, args.downbeat, args.beat_model)
    if len(beats) < 5:
        raise ValueError("Couldn't establish a four-beat grid for the audio")
    bars = min((len(beats)-1)//4, max(1, int(np.count_nonzero(beats < len(audio)/AUDIO_RATE)+3)//4))
    if args.bars is not None:
        bars = min(args.bars, bars)
    markers = infer_chords(harmonic_notes, beats, bars)
    source = source_midi(notes, harmonic_notes, beats, bars, markers)
    source_path = args.out/"transcription.mid"
    source.save(source_path)
    audio_lead = None
    # Preserve a supplied lead or a separated vocal without mixing the original accompaniment in.
    if lead_mode in {"provided", "vocals"} and not args.synth_lead:
        start = round(beats[0] * AUDIO_RATE)
        left = max(0, start)
        right = round(beats[bars*4] * AUDIO_RATE)
        audio_lead = np.pad(candidates[lead_mode][left:right], ((max(0, -start), 0), (0, 0)))
    analysis = {
        "input": args.input.name, "separation": "HT Demucs" if source_stems else "none",
        "lead_analysis": lead_mode, "lead_audio_preserved": audio_lead is not None,
        "beat_tracker": tracker, "meter": meter, "first_downbeat_seconds": float(beats[0]),
        "beats_seconds": beats[:bars*4+1].tolist(), "lead_notes_transcribed": len(notes),
        "low_level_lead_notes_rejected": raw_lead_count-len(notes),
        "harmonic_notes_transcribed": len(harmonic_notes), "chord_estimates": markers,
    }
    return source, source_path, bars, audio_activity(audio, beats, bars), audio_lead, analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "checkpoint", "character_checkpoint", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--style", choices=("metal", "rock"), default="metal")
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--synth", type=Path)
    parser.add_argument("--midi-only", action="store_true", help="Save MIDI and analysis without rendering audio")
    parser.add_argument("--guitar-bank", type=Path)
    parser.add_argument("--clean-bank", type=Path)
    parser.add_argument("--drum-bank", type=Path)
    parser.add_argument("--mute-bank", type=Path, help="Recorded palm-mute sample bank")
    parser.add_argument("--guitar-expression", type=Path, help="Learned guitar note-duration model")
    parser.add_argument("--vibrato-profile", type=Path, help="Measured electric guitar vibrato profile")
    parser.add_argument("--bass-tab-profile", type=Path, help="Guitar-conditioned bass timing profile")
    parser.add_argument("--tab-sequence-model", type=Path, help="Lead guitar string and fret path model")
    parser.add_argument("--phrase-guitar-model", type=Path, help="Four-bar rhythm guitar model")
    parser.add_argument("--motif-continuation-model", type=Path, help="Lead guitar melodic continuation model")
    parser.add_argument("--riff-model", type=Path, help="Learned two-bar guitar continuation model")
    parser.add_argument("--pitch-model", type=Path)
    parser.add_argument("--separator-model", type=Path)
    parser.add_argument("--beat-model", type=Path)
    parser.add_argument("--beat-guide", type=Path, help="Optional tempo map from a time-aligned 4/4 MIDI")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--lead", choices=("auto", "vocals", "other", "mix"), default="auto")
    parser.add_argument("--lead-stem", type=Path, help="Time-aligned isolated lead or vocal")
    parser.add_argument("--subtract-lead", action="store_true", help="Subtract a sample-aligned supplied lead from the mix for chord analysis")
    parser.add_argument("--synth-lead", action="store_true", help="Render the transcribed lead instead of mixing an isolated vocal or stem")
    parser.add_argument("--lead-track", type=int, help="Zero-based lead track for MIDI input")
    parser.add_argument("--bpm", type=float, help="Override the estimated audio tempo")
    parser.add_argument("--downbeat", type=float, help="Seconds from the audio start to the first downbeat")
    parser.add_argument("--bars", type=int)
    args = parser.parse_args()
    if not args.midi_only and (args.synth is None or args.soundfont is None):
        parser.error("Audio rendering needs --synth and --soundfont. Use --midi-only for symbolic evaluation.")
    if args.bars is not None and args.bars < 1:
        parser.error("--bars must be positive")
    if args.beat_guide is not None and (args.bpm is not None or args.downbeat is not None):
        parser.error("Choose a MIDI beat guide or fixed tempo/downbeat overrides")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        midi_input = args.input.suffix.casefold() in {".mid", ".midi"}
        if midi_input:
            source, source_path, bars = MidiFile(args.input), args.input, args.bars
            energy = lead_audio = None
            analysis = {"input": args.input.name, "input_format": "MIDI"}
        else:
            source, source_path, bars, energy, lead_audio, analysis = from_audio(args)
        parts = read_parts(source_path.read_bytes())
        lead_key = select_lead_key(parts, args.lead_track if midi_input else 1)
        notes = monophonic(parts[lead_key])
        length = ceil(max(pos+duration for track in parts.values() for pos, _, duration in track) / 16)
        bars = min(length, bars) if midi_input and bars is not None else bars or length
        notes = [(pos, pitch, min(duration, bars*16-pos)) for pos, pitch, duration in notes if pos < bars*16]
        if not notes:
            raise ValueError("The requested excerpt has no melody")
        tempo = next((round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
        destination = args.out/"cover.mid"
        riff_model = None
        if args.riff_model is not None:
            from .riff import load_riff_model

            riff_model = load_riff_model(args.riff_model)
        bass_attack_table = None
        if args.bass_tab_profile is not None:
            bass_attack_table = json.loads(args.bass_tab_profile.read_text(encoding="utf-8"))["bass_tabs"]["attack_table"]
        tab_sequence = None
        if args.tab_sequence_model is not None:
            from .tab_sequence import load_sequence

            tab_sequence = load_sequence(args.tab_sequence_model)
        phrase_guitar = None
        if args.phrase_guitar_model is not None:
            from .phrase_guitar import load_phrase

            phrase_guitar = load_phrase(args.phrase_guitar_model)
        motif_model = None
        if args.motif_continuation_model is not None:
            from .motif_continuation import load_motif

            motif_model = load_motif(args.motif_continuation_model)
        result = write_character_cover(destination, load_planner(args.checkpoint),
                                       load_character_adapter(args.character_checkpoint), source, parts,
                                       lead_key, notes, bars, tempo, args.style,
                                       energy_profile=energy, performance=True,
                                       guitar_expression=args.guitar_expression, riff_model=riff_model,
                                       vibrato_profile=args.vibrato_profile, bass_attack_table=bass_attack_table,
                                       tab_sequence=tab_sequence, phrase_guitar=phrase_guitar,
                                       motif_continuation=motif_model)
        banks = {key: bank for key, bank in (("guitar", args.guitar_bank), ("clean", args.clean_bank),
                                             ("drums", args.drum_bank)) if bank is not None}
        if not args.midi_only:
            result["audio"] = render_mix(destination, args.out, args.synth, args.soundfont,
                                         lead_audio=lead_audio, style=args.style, banks=banks, mute_bank=args.mute_bank)
        result["source_analysis"] = analysis
        (args.out/"cover.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(f"{args.out}: {bars} bars, {len(result['riff_returns'])} recurring riffs")
    except (ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
