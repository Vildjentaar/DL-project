"""GM drum notes to 12 drum classes (S6).

The class set is the drum vocabulary used by the tokenizer. Each class has a
representative GM note used when decoding back to MIDI; render/drum_map.py later
converts these to the note numbers a given drum plugin expects.
"""

from __future__ import annotations

DRUM_CLASSES = [
    "kick", "snare", "side_stick_clap", "closed_hat", "open_hat", "pedal_hat",
    "tom_low", "tom_mid", "tom_high", "crash", "ride", "other_perc",
]
CLASS_INDEX = {name: i for i, name in enumerate(DRUM_CLASSES)}

_GM_TO_CLASS = {
    35: "kick", 36: "kick",
    38: "snare", 40: "snare",
    37: "side_stick_clap", 39: "side_stick_clap",
    42: "closed_hat", 46: "open_hat", 44: "pedal_hat",
    41: "tom_low", 43: "tom_low",
    45: "tom_mid", 47: "tom_mid",
    48: "tom_high", 50: "tom_high",
    49: "crash", 52: "crash", 55: "crash", 57: "crash",
    51: "ride", 53: "ride", 59: "ride",
}

# Representative GM note per class, used when decoding tokens back to MIDI
CLASS_TO_GM = {
    "kick": 36, "snare": 38, "side_stick_clap": 39, "closed_hat": 42,
    "open_hat": 46, "pedal_hat": 44, "tom_low": 41, "tom_mid": 45,
    "tom_high": 48, "crash": 49, "ride": 51, "other_perc": 56,
}


def gm_to_class(note: int) -> int:
    """Class index for a GM drum note; unmapped notes become other_perc."""
    return CLASS_INDEX[_GM_TO_CLASS.get(int(note), "other_perc")]


def class_to_gm(idx: int) -> int:
    return CLASS_TO_GM[DRUM_CLASSES[idx]]
