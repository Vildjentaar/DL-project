"""Audio and MIDI synthesis utilities for generation inspection and audio evaluation.

Converts REMI Event objects into PrettyMIDI objects and synthesizes listenable WAV files.
Includes a procedural drum synthesizer so drum audio renders crisply without needing external soundfonts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import numpy as np
import pretty_midi
from scipy.io import wavfile

from ..data.drums import class_to_gm
from ..tokens.encode import Event

ROLE_GM_PROGRAM = {
    "drums": 0,
    "bass": 33,       # Electric Bass (finger)
    "rhythm": 29,     # Overdriven Guitar
    "lead": 30,       # Distortion Guitar
}


def _synth_drum_class(cls_idx: int, fs: int = 44100) -> np.ndarray:
    """Generate a procedural drum hit sample for a drum class."""
    # Kick (0): rapid pitch-decaying low sine wave
    if cls_idx == 0:
        dur = 0.28
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        freq = 45.0 + 120.0 * np.exp(-t * 30.0)
        phase = 2 * np.pi * np.cumsum(freq) / fs
        env = np.exp(-t * 14.0)
        return 0.85 * np.sin(phase) * env

    # Snare (1): snappy white noise + 185Hz body tone
    elif cls_idx == 1:
        dur = 0.22
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        noise = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 22.0)
        tone = np.sin(2 * np.pi * 185.0 * t) * np.exp(-t * 18.0)
        return 0.60 * noise + 0.35 * tone

    # Side-stick / clap (2): short wooden click
    elif cls_idx == 2:
        dur = 0.08
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        noise = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 50.0)
        tone = np.sin(2 * np.pi * 420.0 * t) * np.exp(-t * 40.0)
        return 0.50 * noise + 0.40 * tone

    # Closed hat / pedal hat (3, 5): tight metallic click
    elif cls_idx in (3, 5):
        dur = 0.06
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        noise = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 70.0)
        return 0.45 * noise

    # Open hat (4): sustained metallic sizzle
    elif cls_idx == 4:
        dur = 0.35
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        noise = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 12.0)
        return 0.45 * noise

    # Toms (6, 7, 8): resonant pitch-drop tones
    elif cls_idx in (6, 7, 8):
        base_f = {6: 75.0, 7: 105.0, 8: 140.0}[cls_idx]
        dur = 0.30
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        freq = base_f + 60.0 * np.exp(-t * 20.0)
        phase = 2 * np.pi * np.cumsum(freq) / fs
        env = np.exp(-t * 10.0)
        noise = np.random.uniform(-0.2, 0.2, len(t)) * np.exp(-t * 30.0)
        return 0.70 * np.sin(phase) * env + noise

    # Crash / Ride / Other (9, 10, 11): wide cymbal wash
    else:
        dur = 0.60
        t = np.linspace(0, dur, int(fs * dur), endpoint=False)
        noise = np.random.uniform(-1, 1, len(t)) * np.exp(-t * 6.0)
        return 0.40 * noise


def events_to_midi(role: str, events: List[Event], tempo: float = 120.0) -> pretty_midi.PrettyMIDI:
    """Convert a list of REMI Events for a role into a PrettyMIDI object."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    is_drum = (role == "drums")
    program = ROLE_GM_PROGRAM.get(role, 0)
    inst = pretty_midi.Instrument(program=program, is_drum=is_drum, name=role)

    sec_per_16th = (60.0 / tempo) / 4.0

    for e in events:
        start = (e.bar * 16 + e.pos) * sec_per_16th
        if is_drum:
            pitch = class_to_gm(e.value)
            end = start + 0.1
        else:
            pitch = int(e.value)
            duration_16ths = max(int(e.dur), 1)
            end = start + duration_16ths * sec_per_16th

        note = pretty_midi.Note(
            velocity=95 if is_drum else 90,
            pitch=pitch,
            start=start,
            end=end,
        )
        inst.notes.append(note)

    pm.instruments.append(inst)
    return pm


def synth_role_audio(role: str, events: List[Event], total_bars: int, tempo: float = 120.0, fs: int = 44100) -> np.ndarray:
    """Synthesize audio buffer for a given role's events."""
    sec_per_16th = (60.0 / tempo) / 4.0
    total_sec = (total_bars * 16 + 4) * sec_per_16th
    total_samples = int(np.ceil(total_sec * fs))
    buffer = np.zeros(total_samples, dtype=np.float32)

    if not events:
        return buffer

    if role == "drums":
        for e in events:
            sample = _synth_drum_class(e.value, fs=fs)
            start_samp = int(np.round((e.bar * 16 + e.pos) * sec_per_16th * fs))
            end_samp = min(len(buffer), start_samp + len(sample))
            length = end_samp - start_samp
            if length > 0:
                buffer[start_samp:end_samp] += sample[:length]
    else:
        pm = events_to_midi(role, events, tempo=tempo)
        audio = pm.synthesize(fs=fs)
        length = min(len(buffer), len(audio))
        buffer[:length] = audio[:length].astype(np.float32)

    return buffer


def render_events_to_wav(
    role: str,
    events: List[Event],
    out_path: Path,
    tempo: float = 120.0,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a single role's events directly to a WAV file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_bar = max((e.bar for e in events), default=0) + 1
    audio = synth_role_audio(role, events, total_bars=max_bar, tempo=tempo, fs=sample_rate)

    peak = np.abs(audio).max()
    if peak > 1e-4:
        audio = audio / peak * 0.90

    int16_audio = (audio * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), sample_rate, int16_audio)
    return out_path


def render_multitrack_to_wav(
    tracks: Dict[str, List[Event]],
    out_path: Path,
    tempo: float = 120.0,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize multiple roles combined into a single mixdown WAV file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_bar = 1
    for events in tracks.values():
        if events:
            max_bar = max(max_bar, max(e.bar for e in events) + 1)

    mix = np.zeros(int(np.ceil((max_bar * 16 + 4) * ((60.0 / tempo) / 4.0) * sample_rate)), dtype=np.float32)
    for role, events in tracks.items():
        role_audio = synth_role_audio(role, events, total_bars=max_bar, tempo=tempo, fs=sample_rate)
        length = min(len(mix), len(role_audio))
        mix[:length] += role_audio[:length]

    peak = np.abs(mix).max()
    if peak > 1e-4:
        mix = mix / peak * 0.90

    int16_audio = (mix * 32767.0).astype(np.int16)
    wavfile.write(str(out_path), sample_rate, int16_audio)
    return out_path
