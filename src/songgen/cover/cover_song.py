"""Produce a rock or metal arrangement from MIDI, WAV or MP3."""

import argparse
from hashlib import file_digest
import json
from math import ceil
from pathlib import Path

from mido import MidiFile, tempo2bpm
import numpy as np
import torch

from .audio_analysis import (AUDIO_RATE, PitchModel, active_audio_bounds, beat_grid, decode_notes,
                             infer_chords, load_audio, midi_beat_guide, source_midi)
from .band_cover import load_planner, select_lead_key, write_character_cover, write_source_aware_cover
from .band_plan import monophonic
from .character import activity_profile, load_character_adapter
from .performance import render_mix
from .pilot_data import inspect_midi_meters, read_parts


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


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _wav_to_mp3(wav: Path, mp3: Path, ffmpeg=None, bitrate: str = "192k") -> Path:
    import subprocess
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    subprocess.run([str(ffmpeg), "-y", "-v", "error", "-i", str(wav), "-b:a", bitrate, str(mp3)], check=True)
    return mp3


def _load_or_separate_stems(audio, separator_model: Path, cache_dir: Path | None, input_sha: str):
    import soundfile as sf
    if cache_dir is None:
        return separate_sources(audio, separator_model), False
    sdir = cache_dir / f"stems_{input_sha[:16]}_{separator_model.stem}"
    names = ("drums", "bass", "other", "vocals")
    if sdir.is_dir() and all((sdir / f"{n}.wav").is_file() for n in names):
        return {n: sf.read(sdir / f"{n}.wav", dtype="float32", always_2d=True)[0] for n in names}, True
    stems = separate_sources(audio, separator_model)
    sdir.mkdir(parents=True, exist_ok=True)
    for n, arr in stems.items():
        sf.write(sdir / f"{n}.wav", arr, AUDIO_RATE, subtype="FLOAT")
    return stems, False


def from_audio(args):
    import hashlib
    import shutil
    import soundfile as sf

    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            ffmpeg = get_ffmpeg_exe()
        except ImportError:
            pass
    if args.pitch_model is None:
        raise ValueError("Audio input requires the Basic Pitch ONNX model")
    if args.bpm is not None and not 30 <= args.bpm <= 300:
        raise ValueError("Tempo must be 30–300 BPM")

    input_sha = _file_sha256(args.input)
    cache_dir = getattr(args, "cache_dir", None)
    analysis_dir = None
    if cache_dir is not None:
        chord_mode = getattr(args, "chord_mode", "legacy")
        key_payload = json.dumps({
            "timing_version": "timing_v2",
            "chord_mode": chord_mode,
            "input_sha": input_sha,
            "lead": args.lead,
            "lead_stem_sha": _file_sha256(args.lead_stem) if args.lead_stem else None,
            "subtract_lead": bool(args.subtract_lead),
            "synth_lead": bool(args.synth_lead),
            "separator": args.separator_model.name if args.separator_model else None,
            "pitch": args.pitch_model.name,
            "beat": args.beat_model.name if args.beat_model else None,
            "beat_guide_sha": _file_sha256(args.beat_guide) if args.beat_guide else None,
            "bpm": args.bpm,
            "downbeat": args.downbeat,
            "bars": args.bars,
        }, sort_keys=True)
        cache_key = hashlib.sha256(key_payload.encode()).hexdigest()[:16]
        analysis_dir = cache_dir / f"analysis_{cache_key}"
        if (analysis_dir / "analysis.json").is_file() and (analysis_dir / "transcription.mid").is_file():
            analysis = json.loads((analysis_dir / "analysis.json").read_text(encoding="utf-8"))
            analysis["cache_hit"] = {"stems": True, "analysis": True}
            source_path = args.out / "transcription.mid"
            shutil.copy2(analysis_dir / "transcription.mid", source_path)
            source = MidiFile(source_path)
            energy = np.load(analysis_dir / "energy.npy")
            lead_wav = analysis_dir / "lead_audio.wav"
            audio_lead = sf.read(lead_wav, dtype="float32", always_2d=True)[0] if lead_wav.is_file() else None
            bars = int(analysis["bars"])
            return source, source_path, bars, energy, audio_lead, analysis

    audio = load_audio(args.input, ffmpeg)
    if args.downbeat is not None and not 0 <= args.downbeat < len(audio) / AUDIO_RATE:
        raise ValueError("The first downbeat must be inside the audio")
    pitch = PitchModel(args.pitch_model)
    stems_cached = False
    if args.separator_model:
        source_stems, stems_cached = _load_or_separate_stems(audio, args.separator_model, cache_dir, input_sha)
    else:
        source_stems = {}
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
    chord_mode = getattr(args, "chord_mode", "legacy")
    bass_notes = None
    if provided is not None:
        harmonic_audio = audio - provided if args.subtract_lead else audio
        harmonic_notes = decode_notes(*pitch.activations(harmonic_audio))
    elif source_stems and chord_mode != "legacy":
        harmonic_notes = decode_notes(*pitch.activations(source_stems["other"]))
        bass_notes = decode_notes(*pitch.activations(source_stems["bass"]))
    elif source_stems:
        harmonic_audio = source_stems["bass"] + source_stems["other"]
        harmonic_notes = decode_notes(*pitch.activations(harmonic_audio))
    else:
        harmonic_notes = decode_notes(*pitch.activations(audio))
    if args.beat_guide is not None:
        beats, tracker, meter = midi_beat_guide(args.beat_guide)
        first_active, last_active = active_audio_bounds(audio, AUDIO_RATE)
        timing_info = {
            "first_active_audio_s": round(first_active, 3),
            "last_active_audio_s": round(last_active, 3),
            "first_detected_downbeat_s": round(float(beats[0]), 3),
            "leading_pickup_detected": False,
            "prefix_bars_added": 0,
            "beat_repairs": [],
        }
        bars = (len(beats) - 1) // 4
    else:
        beats, tracker, meter, timing_info = beat_grid(audio, args.bpm, args.downbeat, args.beat_model, return_info=True)
        if len(beats) < 5:
            raise ValueError("Couldn't establish a four-beat grid for the audio")
        med_ibi = float(np.median(np.diff(beats)))
        # Count bars through active audio end (requiring >15% of a beat past a bar boundary to open another bar)
        # so trailing silence / reverb tails do not add phantom bars.
        active_end = timing_info["last_active_audio_s"]
        active_beats = int(np.count_nonzero(beats < active_end - 0.15 * med_ibi))
        bars = min((len(beats) - 1) // 4, max(1, (active_beats + 3) // 4))
    if len(beats) < 5:
        raise ValueError("Couldn't establish a four-beat grid for the audio")
    if args.bars is not None:
        bars = min(args.bars, bars)
    markers = infer_chords(harmonic_notes, beats, bars, bass_notes=bass_notes, mode=chord_mode)
    all_harmonic_for_midi = sorted(harmonic_notes + (bass_notes or []), key=lambda n: (n.start, n.pitch))
    source = source_midi(notes, all_harmonic_for_midi, beats, bars, markers)
    source_path = args.out/"transcription.mid"
    source.save(source_path)
    audio_lead = None
    # Preserve a supplied lead or a separated vocal without mixing the original accompaniment in.
    if lead_mode in {"provided", "vocals"} and not args.synth_lead:
        start = round(beats[0] * AUDIO_RATE)
        left = max(0, start)
        right = round(beats[bars*4] * AUDIO_RATE)
        audio_lead = np.pad(candidates[lead_mode][left:right], ((max(0, -start), 0), (0, 0)))
    energy = audio_activity(audio, beats, bars)
    analysis = {
        "input": args.input.name, "input_sha256": input_sha,
        "separation": "HT Demucs" if source_stems else "none",
        "lead_analysis": lead_mode, "lead_audio_preserved": audio_lead is not None,
        "beat_tracker": tracker, "meter": meter, "bars": bars,
        "first_downbeat_seconds": float(beats[0]),
        "median_bpm": round(float(60.0 / np.median(np.diff(beats[:bars*4+1]))), 2),
        "timing_diagnostics": timing_info,
        "beats_seconds": beats[:bars*4+1].tolist(), "lead_notes_transcribed": len(notes),
        "low_level_lead_notes_rejected": raw_lead_count-len(notes),
        "harmonic_notes_transcribed": len(harmonic_notes), "bass_notes_transcribed": len(bass_notes) if bass_notes is not None else None,
        "chord_mode": chord_mode, "chord_estimates": markers,
        "cache_hit": {"stems": stems_cached, "analysis": False},
    }
    if analysis_dir is not None:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, analysis_dir / "transcription.mid")
        np.save(analysis_dir / "energy.npy", energy)
        if audio_lead is not None:
            sf.write(analysis_dir / "lead_audio.wav", audio_lead, AUDIO_RATE, subtype="FLOAT")
        (analysis_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return source, source_path, bars, energy, audio_lead, analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "checkpoint", "character_checkpoint", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--style", choices=("metal", "rock"), default="metal")
    parser.add_argument("--arrangement-mode", choices=("character", "A", "B", "C", "D", "E", "E2"), default="character",
                        help="character: legacy character_groove pipeline; A/B/C/D/E/E2: single-checkpoint source_aware pipeline")
    parser.add_argument("--chord-mode", choices=("legacy", "bass_only", "bass_aware"), default="legacy",
                        help="legacy: original infer_chords on bass+other; bass_only/bass_aware: separate bass stem evidence")
    parser.add_argument("--full-song", action="store_true",
                        help="Enable full-song section contrast, silent-slot masking, and transition-gated fills (modes A-E2)")
    parser.add_argument("--add-solo", action="store_true",
                        help="Add a 4-bar lead guitar solo in an existing silent-lead gap (modes D/E/E2)")
    parser.add_argument("--solo-mode", choices=("legacy", "phrased", "melodic_v2"), default="legacy",
                        help="legacy: original solo; phrased: v1 phrased solo; melodic_v2: motif-adapted phrasing + short-gap answer")
    parser.add_argument("--guitar-articulation", choices=("legacy", "articulated_v1", "tab_pick_v1"), default="legacy",
                        help="legacy: Mode E baseline; articulated_v1: gate/vel separation; tab_pick_v1: polyphonic string/fret + pick-direction & mute planner")
    parser.add_argument("--riff-phrase-mode", choices=("legacy", "phrase_answer_v1", "phrase_answer_v2", "phrase_answer_v3"), default="legacy",
                        help="legacy: baseline; phrase_answer_v1/v2/v3: bars 1-3 core preserved with increasingly strict context-gated bar-4 phrasing")
    parser.add_argument("--section-energy-mode", choices=("legacy", "role_guided_v1", "role_guided_v2", "role_guided_v3"), default="legacy",
                        help="legacy: baseline; role_guided_v1/v2/v3: source role-guided energy (v3 trims only lead-competing guitar off-beat steps)")
    parser.add_argument("--harmony-color-mode", choices=("legacy", "color_layer_v1"), default="legacy",
                        help="legacy: Mode E baseline power-chord harmony; color_layer_v1: clean upper 3rd voice when lead lacks 3rd")
    parser.add_argument("--velocity-model-checkpoint", type=Path,
                        help="Optional role-based velocity/accent checkpoint preserving note positions and riff core")
    parser.add_argument("--riff-cell-ranker-scope",
                        choices=("off", "section_cells", "transitions_only", "small_edit_rule", "small_edit_joint8"),
                        default="off",
                        help="Opt-in Mode E cell ranker / V2b small-edit refiner scope (default: off)")
    parser.add_argument("--riff-cell-ranker-checkpoint", type=Path, default=None,
                        help="Optional frozen joint8/indep3 checkpoint for --riff-cell-ranker-scope")
    parser.add_argument("--riff-cell-ranker-alpha", type=float, default=0.25,
                        help="Train-prior centering weight for opt-in riff cell ranker")
    parser.add_argument("--riff-cell-ranker-margin", type=float, default=0.0,
                        help="Minimum score margin over V2b default required to apply opt-in edit")
    parser.add_argument("--busy-lead-velocity-cap", action="store_true",
                        help="Optional deterministic rhythm-guitar velocity cap under busy lead preserving strong-beat contrast")
    parser.add_argument("--lead-harmony-checkpoint", type=Path,
                        help="Optional melody-only contextual harmony checkpoint (keeps BandPlanner groove frozen)")
    parser.add_argument("--silent-reranker-checkpoint", type=Path,
                        help="Optional V7 silent-bar top-3 reranker checkpoint (requires --lead-harmony-checkpoint; never loads in multi-track mode)")
    parser.add_argument("--guitar-render-profile", choices=("standard", "stereo_double", "stereo_palm_mute"), default="standard",
                        help="standard: mono rhythm track; stereo_double: L/R doubled guitar; stereo_palm_mute: stereo open + recorded palm_mutes.npz")
    parser.add_argument("--mix-profile", choices=("standard", "vocal_focus_v1"), default="standard",
                        help="standard: legacy mix; vocal_focus_v1: guitar-only dynamic vocal presence carve + preserved drum/bass impact")
    parser.add_argument("--riff-selector-checkpoint", type=Path, help="Optional trained RiffCellSelector checkpoint for mode E2")
    parser.add_argument("--riff-selector-scope", choices=("all", "phrase_endings"), default="all",
                        help="all: learned model picks cell + ending; phrase_endings: rule keeps riff core, model picks 4th-bar endings only")
    parser.add_argument("--export-metal-gtx", action="store_true",
                        help="Also export a separate Metal GTX Full keyswitch rhythm MIDI (cover_metal_gtx_rhythm.mid) while preserving cover.mid")
    parser.add_argument("--cache-dir", type=Path,
                        help="Cache separated stems and audio transcription/beat analysis for fast re-runs")
    parser.add_argument("--mp3", action="store_true", help="Also encode cover.mp3 alongside cover.wav")
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--synth", type=Path)
    parser.add_argument("--midi-only", action="store_true", help="Save MIDI and analysis without rendering audio")
    parser.add_argument("--export-aligned-lead", action="store_true",
                        help="Save any aligned source vocal/lead for an external renderer")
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
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    if not args.checkpoint.is_file():
        parser.error(f"Planner checkpoint not found: {args.checkpoint}")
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
        if not parts and midi_input:
            m_info = inspect_midi_meters(source)
            if not m_info["supported_4_4"]:
                raise ValueError(
                    f"Unsupported non-4/4 time signature ({m_info['category']}: meters={m_info['unique_meters']}, "
                    f"changes={m_info['effective_changes']}). Native 4/4 is required; bar boundaries are not distorted."
                )
        lead_key = select_lead_key(parts, args.lead_track if midi_input else 1)
        notes = monophonic(parts[lead_key])
        length = ceil(max(pos+duration for track in parts.values() for pos, _, duration in track) / 16)
        bars = min(length, bars) if midi_input and bars is not None else bars or length
        notes = [(pos, pitch, min(duration, bars*16-pos)) for pos, pitch, duration in notes if pos < bars*16]
        if not notes:
            raise ValueError("The requested excerpt has no melody")
        tempo = next((round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
        destination = args.out/"cover.mid"
        if args.arrangement_mode != "character":
            forbidden = [flag for flag, val in (
                ("--riff-model", args.riff_model), ("--tab-sequence-model", args.tab_sequence_model),
                ("--phrase-guitar-model", args.phrase_guitar_model),
                ("--motif-continuation-model", args.motif_continuation_model),
                ("--bass-tab-profile", args.bass_tab_profile),
            ) if val is not None]
            if forbidden:
                raise ValueError(f"--arrangement-mode {args.arrangement_mode} forbids legacy adapter args: {forbidden}")
            if str(args.character_checkpoint) not in ("-", "none", "NONE"):
                raise ValueError(f"Pass '-' for character_checkpoint when using --arrangement-mode {args.arrangement_mode}")
            result = write_source_aware_cover(
                destination, load_planner(args.checkpoint), source, parts, lead_key, notes, bars, tempo, args.style,
                mode=args.arrangement_mode, start_bar=1, use_markers=True,
                full_song=args.full_song, add_solo=args.add_solo, solo_mode=args.solo_mode,
                preserve_source_lead=True,
                energy_profile=energy,
                riff_selector_checkpoint=args.riff_selector_checkpoint,
                riff_selector_scope=args.riff_selector_scope,
                guitar_articulation=args.guitar_articulation,
                riff_phrase_mode=args.riff_phrase_mode,
                section_energy_mode=args.section_energy_mode,
                harmony_color_mode=args.harmony_color_mode,
                velocity_model_checkpoint=args.velocity_model_checkpoint,
                busy_lead_velocity_cap=args.busy_lead_velocity_cap,
                lead_harmony_checkpoint=args.lead_harmony_checkpoint,
                silent_reranker_checkpoint=args.silent_reranker_checkpoint,
                riff_cell_ranker_checkpoint=args.riff_cell_ranker_checkpoint,
                riff_cell_ranker_scope=args.riff_cell_ranker_scope,
                riff_cell_ranker_alpha=args.riff_cell_ranker_alpha,
                riff_cell_ranker_margin=args.riff_cell_ranker_margin,
            )
            result["arrangement_pipeline"] = f"source_aware_{args.arrangement_mode}"
            result["character_groove_loaded"] = False
            result["arrangement_density_loaded"] = False
            result["legacy_models_loaded"] = []
            result["weights_loaded"] = {
                "band_planner": {"path": str(args.checkpoint.resolve()), "sha256": _file_sha256(args.checkpoint)},
                "velocity_model": {"path": str(args.velocity_model_checkpoint.resolve()), "sha256": _file_sha256(args.velocity_model_checkpoint)}
                if args.velocity_model_checkpoint else None,
                "lead_harmony": {"path": str(args.lead_harmony_checkpoint.resolve()), "sha256": _file_sha256(args.lead_harmony_checkpoint)}
                if args.lead_harmony_checkpoint else None,
                "silent_reranker": {"path": str(args.silent_reranker_checkpoint.resolve()), "sha256": _file_sha256(args.silent_reranker_checkpoint)}
                if args.silent_reranker_checkpoint else None,
                "separator": {"path": str(args.separator_model.resolve()), "sha256": _file_sha256(args.separator_model)}
                if (not midi_input and args.separator_model) else None,
                "pitch_model": {"path": str(args.pitch_model.resolve()), "sha256": _file_sha256(args.pitch_model)}
                if (not midi_input and args.pitch_model) else None,
                "beat_model": {"path": str(args.beat_model.resolve()), "sha256": _file_sha256(args.beat_model)}
                if (not midi_input and args.beat_model) else None,
            }
        else:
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
            result["arrangement_pipeline"] = "legacy_character_groove"
        if args.export_metal_gtx:
            from .metal_gtx import export_metal_gtx_from_cover

            result["metal_gtx_export"] = export_metal_gtx_from_cover(
                destination,
                result,
                args.out / "cover_metal_gtx_rhythm.mid",
                output_json_path=args.out / "metal_gtx_export.json",
            )
        if args.export_aligned_lead and lead_audio is not None:
            import soundfile as sf

            beats_seconds = analysis["beats_seconds"]
            frames = round(beats_seconds[-1] * AUDIO_RATE) - round(beats_seconds[0] * AUDIO_RATE)
            aligned = lead_audio[:frames]
            if len(aligned) < frames:
                aligned = np.pad(aligned, ((0, frames - len(aligned)), (0, 0)))
            sf.write(args.out / "aligned_lead.wav", aligned, AUDIO_RATE, subtype="FLOAT")
        banks = {key: bank for key, bank in (("guitar", args.guitar_bank), ("clean", args.clean_bank),
                                             ("drums", args.drum_bank)) if bank is not None}
        if not args.midi_only:
            result["audio"] = render_mix(destination, args.out, args.synth, args.soundfont,
                                         lead_audio=lead_audio, style=args.style, banks=banks, mute_bank=args.mute_bank,
                                         guitar_render_profile=args.guitar_render_profile, mix_profile=args.mix_profile)
            if args.mp3:
                mp3_path = _wav_to_mp3(args.out / "cover.wav", args.out / "cover.mp3", args.ffmpeg)
                result["audio"]["mp3"] = str(mp3_path)
        result["source_analysis"] = analysis
        (args.out/"cover.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(f"{args.out}: pipeline={result['arrangement_pipeline']}, {bars} bars, notes={result['notes_by_role']}")
    except (ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
