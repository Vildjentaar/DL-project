"""Pydantic schemas and GM family mappings for LLM role picking (S5).

Roles are functional categories, not instrument names:
  - drums: rhythm foundation / percussion
  - bass: harmonic root / low-end foundation
  - rhythm: harmonic backing, chordal accompaniment (guitars, keys, synth pads)
  - lead: primary melodic voice (lead synth, lead guitar, solo instrument, vocal line)
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


# Standard General MIDI 1 instrument families (0-indexed GM program 0..127)
GM_FAMILIES = [
    (0, 7, "piano"),
    (8, 15, "chromatic_percussion"),
    (16, 23, "organ"),
    (24, 31, "guitar"),
    (32, 39, "bass"),
    (40, 47, "strings"),
    (48, 55, "ensemble"),
    (56, 63, "brass"),
    (64, 71, "reed"),
    (72, 79, "pipe"),
    (80, 87, "synth_lead"),
    (88, 95, "synth_pad"),
    (96, 103, "synth_effects"),
    (104, 111, "ethnic"),
    (112, 119, "percussive"),
    (120, 127, "sound_effects"),
]

GM_PROGRAM_NAMES = [
    # Piano (0-7)
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano",
    "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
    # Chromatic Percussion (8-15)
    "Celesta", "Glockenspiel", "Music Box", "Vibraphone", "Marimba", "Xylophone", "Tubular Bells", "Dulcimer",
    # Organ (16-23)
    "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ",
    "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
    # Guitar (24-31)
    "Acoustic Guitar (nylon)", "Acoustic Guitar (steel)", "Electric Guitar (jazz)", "Electric Guitar (clean)",
    "Electric Guitar (muted)", "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics",
    # Bass (32-39)
    "Acoustic Bass", "Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass",
    "Slap Bass 1", "Slap Bass 2", "Synth Bass 1", "Synth Bass 2",
    # Strings (40-47)
    "Violin", "Viola", "Cello", "Contrabass", "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp", "Timpani",
    # Ensemble (48-55)
    "String Ensemble 1", "String Ensemble 2", "Synth Strings 1", "Synth Strings 2",
    "Choir Aahs", "Voice Oohs", "Synth Choir", "Orchestra Hit",
    # Brass (56-63)
    "Trumpet", "Trombone", "Tuba", "Muted Trumpet", "French Horn", "Brass Section", "Synth Brass 1", "Synth Brass 2",
    # Reed (64-71)
    "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax", "Oboe", "English Horn", "Bassoon", "Clarinet",
    # Pipe (72-79)
    "Piccolo", "Flute", "Recorder", "Pan Flute", "Blown Bottle", "Shakuhachi", "Whistle", "Ocarina",
    # Synth Lead (80-87)
    "Lead 1 (square)", "Lead 2 (sawtooth)", "Lead 3 (calliope)", "Lead 4 (chiff)",
    "Lead 5 (charang)", "Lead 6 (voice)", "Lead 7 (fifths)", "Lead 8 (bass + lead)",
    # Synth Pad (88-95)
    "Pad 1 (new age)", "Pad 2 (warm)", "Pad 3 (polysynth)", "Pad 4 (choir)",
    "Pad 5 (bowed)", "Pad 6 (metallic)", "Pad 7 (halo)", "Pad 8 (sweep)",
    # Synth Effects (96-103)
    "FX 1 (rain)", "FX 2 (soundtrack)", "FX 3 (crystal)", "FX 4 (atmosphere)",
    "FX 5 (brightness)", "FX 6 (goblins)", "FX 7 (echoes)", "FX 8 (sci-fi)",
    # Ethnic (104-111)
    "Sitar", "Banjo", "Shamisen", "Koto", "Kalimba", "Bagpipe", "Fiddle", "Shanai",
    # Percussive (112-119)
    "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock", "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal",
    # Sound Effects (120-127)
    "Guitar Fret Noise", "Breath Noise", "Seashore", "Bird Tweet", "Telephone Ring", "Helicopter", "Applause", "Gunshot"
]


def gm_family(program: int, is_drum: bool = False) -> str:
    """Return the GM family category name for a given program and drum flag."""
    if is_drum:
        return "drums"
    program = max(0, min(127, int(program)))
    for start, end, name in GM_FAMILIES:
        if start <= program <= end:
            return name
    return "other"


def gm_program_name(program: int, is_drum: bool = False) -> str:
    """Return human-readable GM instrument name."""
    if is_drum:
        return "Standard Drum Kit"
    program = max(0, min(127, int(program)))
    return GM_PROGRAM_NAMES[program]


class CandidateTrack(BaseModel):
    """Features of a single candidate track passed to the LLM."""
    track_idx: int
    name: str
    program: int
    program_name: str
    family: str
    is_drum: bool
    n_notes: int
    pitch_range: tuple[int, int]
    mean_polyphony: float
    notes_per_bar: float


class SingleRolePick(BaseModel):
    """The model's decision for a single functional role."""
    track_idx: Optional[int] = Field(
        default=None,
        description="0-based track_idx of the single best candidate track, or null to abstain."
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 to 1.0 in this pick."
    )
    reasoning: str = Field(
        default="",
        description="Short, 1-sentence musical justification for this pick or abstention."
    )


class RolePickResponse(BaseModel):
    """Structured response required from the LLM for one song."""
    rhythm: SingleRolePick = Field(
        default_factory=SingleRolePick,
        description="Pick for the harmonic rhythm role (e.g. rhythm guitar, piano/keys, organ, synth pad)."
    )
    lead: SingleRolePick = Field(
        default_factory=SingleRolePick,
        description="Pick for the lead melody role (e.g. lead synth, lead guitar, vocal line, solo instrument)."
    )
    bass: Optional[SingleRolePick] = Field(
        default=None,
        description="Optional verification of the bass role if ambiguous."
    )


class SongRolePicks(BaseModel):
    """Final resolved picks for a song across all four roles."""
    song_id: str
    prompt_version: str
    model_version: str
    picks: dict[str, Optional[int]]          # role -> track_idx or None
    confidences: dict[str, float]            # role -> confidence
    families: dict[str, str]                 # role -> instrument family
    sources: dict[str, str]                  # role -> "rule" | "llm" | "abstain"
    reasonings: dict[str, str]               # role -> reasoning string
