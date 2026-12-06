"""Closed vocabulary for the REMI-style token scheme (S7).

Token groups are contiguous id ranges, which makes the grammar-constrained
decoder (S9) a matter of masking ranges. No velocity tokens in the MVP.
"""

from __future__ import annotations

from ..data.drums import DRUM_CLASSES

ROLES = ["drums", "bass", "rhythm", "lead"]  # also the generation order
LABELS = ["intro", "verse", "chorus", "bridge", "outro"]
MODES = ["major", "minor"]
DUR_BUCKETS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]  # in 16th notes
PITCH_LO, PITCH_HI = 24, 95
# Pitches are folded by octave into the role's range; all lie inside 24..95
ROLE_RANGE = {"bass": (28, 67), "rhythm": (40, 88), "lead": (40, 95)}
N_POS = 16
N_INTENSITY = 8
N_DENSITY = 5
N_TEMPO = 5
MAX_CHUNK_BARS = 8

_tokens: list[str] = []
GROUPS: dict[str, tuple[int, int]] = {}


def _add(group: str, names: list[str]) -> None:
    start = len(_tokens)
    _tokens.extend(names)
    GROUPS[group] = (start, len(_tokens))


_add("special", ["PAD", "BOS", "EOS", "COND", "REF", "CTX", "PREV", "TGT"])
_add("bar", ["BAR"])
_add("pos", [f"POS_{i}" for i in range(N_POS)])
_add("pitch", [f"P_{p}" for p in range(PITCH_LO, PITCH_HI + 1)])
_add("dur", [f"DUR_{d}" for d in DUR_BUCKETS])
_add("drum", [f"DRUM_{c}" for c in DRUM_CLASSES])
_add("role", [f"ROLE_{r}" for r in ROLES])
_add("label", [f"LABEL_{x}" for x in LABELS])
_add("flow", ["FIRST", "CONT"])
_add("intensity", [f"INT_{i}" for i in range(N_INTENSITY)])
_add("density", [f"DENS_{i}" for i in range(N_DENSITY)])
_add("tempo", [f"TEMPO_{i}" for i in range(N_TEMPO)])
_add("mode", [f"MODE_{m}" for m in MODES])
_add("len", [f"LEN_{n}" for n in range(1, MAX_CHUNK_BARS + 1)])
_add("mask", [f"{s}_{r}" for r in ROLES for s in ("ON", "OFF")])
_add("ctxflag", ["HASREF", "NOREF", "HASPREV", "NOPREV"])

TOKENS = list(_tokens)
TOK2ID = {t: i for i, t in enumerate(TOKENS)}
VOCAB_SIZE = len(TOKENS)
assert len(TOK2ID) == VOCAB_SIZE, "duplicate token names"

PAD, BOS, EOS, COND, REF, CTX, PREV, TGT = (TOK2ID[t] for t in _tokens[:8])
BAR = TOK2ID["BAR"]


def in_group(tok: int, group: str) -> bool:
    lo, hi = GROUPS[group]
    return lo <= tok < hi


def group_ids(group: str) -> range:
    return range(*GROUPS[group])


def pos_id(p: int) -> int:
    return GROUPS["pos"][0] + p


def pos_of(tok: int) -> int:
    return tok - GROUPS["pos"][0]


def pitch_id(p: int) -> int:
    return GROUPS["pitch"][0] + (p - PITCH_LO)


def pitch_of(tok: int) -> int:
    return tok - GROUPS["pitch"][0] + PITCH_LO


def dur_id(bucket_idx: int) -> int:
    return GROUPS["dur"][0] + bucket_idx


def dur_index_of(tok: int) -> int:
    return tok - GROUPS["dur"][0]


def drum_id(cls: int) -> int:
    return GROUPS["drum"][0] + cls


def drum_of(tok: int) -> int:
    return tok - GROUPS["drum"][0]


def role_id(role: str) -> int:
    return GROUPS["role"][0] + ROLES.index(role)


def dur_bucket_index(dur16: int) -> int:
    """Nearest bucket (ties go to the shorter one)."""
    return min(range(len(DUR_BUCKETS)), key=lambda i: (abs(DUR_BUCKETS[i] - dur16), i))


def fold_pitch(role: str, pitch: int) -> int:
    """Fold by octaves into the role's range."""
    lo, hi = ROLE_RANGE[role]
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return pitch
