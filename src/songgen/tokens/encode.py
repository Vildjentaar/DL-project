"""Token encoding/decoding and example assembly (S7).

Sequence layout (loss only on the part after TGT):

  BOS COND <cond tokens>
  [REF  bars of an earlier same-label chunk, same role]
  [CTX  ROLE_a bars  ROLE_b bars ...   roles already generated, in role order]
  [PREV last bars of this role before the chunk]
  TGT   BAR POS pitch DUR ... BAR ... EOS

Pitched roles: POS, then (pitch, DUR) pairs in ascending pitch (chords share a
POS). Drums: POS, then drum-class tokens in ascending class order.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

from . import vocab as V


class Event(NamedTuple):
    bar: int       # bar index within the chunk
    pos: int       # 16th-note position within the bar, 0..15
    value: int     # MIDI pitch (pitched roles) or drum class index (drums)
    dur: int = 0   # duration in 16ths (ignored for drums)


def normalize_events(role: str, events, n_bars: int) -> list[Event]:
    """Apply exactly the information loss the tokens impose: octave folding,
    duration bucketing, de-duplication, sorting."""
    best: dict[tuple[int, int, int], int] = {}
    for e in events:
        if not (0 <= e.bar < n_bars and 0 <= e.pos < V.N_POS):
            continue
        if role == "drums":
            key, d = (e.bar, e.pos, int(e.value)), 0
        else:
            v = V.fold_pitch(role, int(e.value))
            key = (e.bar, e.pos, v)
            d = V.DUR_BUCKETS[V.dur_bucket_index(max(int(e.dur), 1))]
        best[key] = max(best.get(key, 0), d)
    return sorted(Event(b, p, v, d) for (b, p, v), d in best.items())


def encode_bars(role: str, events, n_bars: int) -> list[int]:
    by_bar: dict[int, list[Event]] = defaultdict(list)
    for e in normalize_events(role, events, n_bars):
        by_bar[e.bar].append(e)
    toks: list[int] = []
    for bar in range(n_bars):
        toks.append(V.BAR)
        cur_pos = None
        for e in by_bar[bar]:
            if e.pos != cur_pos:
                toks.append(V.pos_id(e.pos))
                cur_pos = e.pos
            if role == "drums":
                toks.append(V.drum_id(e.value))
            else:
                toks.append(V.pitch_id(e.value))
                toks.append(V.dur_id(V.dur_bucket_index(e.dur)))
    return toks


def decode_bars(role: str, toks) -> tuple[list[Event], int]:
    """Inverse of encode_bars. Raises ValueError on malformed input.
    Returns (events, number of bars)."""
    toks = list(toks)
    events: list[Event] = []
    bar, cur_pos, last_val, i, n = -1, None, None, 0, len(toks)
    while i < n:
        t = toks[i]
        if t == V.EOS:
            break
        if t == V.BAR:
            if cur_pos is not None and last_val is None:
                raise ValueError(f"empty position POS_{cur_pos} before next BAR at {i}")
            bar, cur_pos, last_val = bar + 1, None, None
            i += 1
        elif V.in_group(t, "pos"):
            p = V.pos_of(t)
            if bar < 0 or (cur_pos is not None and p <= cur_pos):
                raise ValueError(f"bad position token at {i}")
            if cur_pos is not None and last_val is None:
                raise ValueError(f"position POS_{cur_pos} had no events before next position at {i}")
            cur_pos, last_val = p, None
            i += 1
        elif role == "drums" and V.in_group(t, "drum"):
            v = V.drum_of(t)
            if cur_pos is None or (last_val is not None and v <= last_val):
                raise ValueError(f"bad drum token at {i}")
            events.append(Event(bar, cur_pos, v, 0))
            last_val = v
            i += 1
        elif role != "drums" and V.in_group(t, "pitch"):
            v = V.pitch_of(t)
            if cur_pos is None or (last_val is not None and v <= last_val):
                raise ValueError(f"bad pitch token at {i}")
            if i + 1 >= n or not V.in_group(toks[i + 1], "dur"):
                raise ValueError(f"pitch without duration at {i}")
            events.append(Event(bar, cur_pos, v, V.DUR_BUCKETS[V.dur_index_of(toks[i + 1])]))
            last_val = v
            i += 2
        else:
            raise ValueError(f"unexpected token {t} at {i}")

    if cur_pos is not None and last_val is None:
        raise ValueError(f"trailing position POS_{cur_pos} without note events at end of sequence")

    return events, bar + 1


@dataclass
class Cond:
    role: str
    label: str
    first: bool
    intensity: float          # 0..1
    density_bucket: int       # 0..N_DENSITY-1, for the target role
    tempo_bucket: int
    mode: str                 # original key mode
    n_bars: int               # 1..MAX_CHUNK_BARS
    mask: dict                # role -> active in this chunk


def intensity_bucket(x: float) -> int:
    return max(0, min(V.N_INTENSITY - 1, int(x * V.N_INTENSITY)))


def cond_tokens(c: Cond, has_ref: bool, has_prev: bool) -> list[int]:
    T = V.TOK2ID
    toks = [
        V.COND, V.role_id(c.role), T[f"LABEL_{c.label}"],
        T["FIRST"] if c.first else T["CONT"],
        T[f"INT_{intensity_bucket(c.intensity)}"],
        T[f"DENS_{c.density_bucket}"], T[f"TEMPO_{c.tempo_bucket}"],
        T[f"MODE_{c.mode}"], T[f"LEN_{c.n_bars}"],
    ]
    toks += [T[f"{'ON' if c.mask.get(r) else 'OFF'}_{r}"] for r in V.ROLES]
    toks.append(T["HASREF" if has_ref else "NOREF"])
    toks.append(T["HASPREV" if has_prev else "NOPREV"])
    return toks


@dataclass
class Example:
    tokens: list[int]
    target_start: int        # first token with loss (the one right after TGT)
    has_ref: bool
    has_prev: bool
    ctx_roles: tuple


def _compose(cond: Cond, target, ref, ctx: dict, prev) -> Example:
    toks = [V.BOS] + cond_tokens(cond, ref is not None, prev is not None)
    if ref is not None:
        toks += [V.REF] + list(ref)
    if ctx:
        toks.append(V.CTX)
        for r in V.ROLES:
            if r in ctx:
                toks += [V.role_id(r)] + list(ctx[r])
    if prev is not None:
        toks += [V.PREV] + list(prev)
    toks.append(V.TGT)
    start = len(toks)
    toks += list(target) + [V.EOS]
    return Example(toks, start, ref is not None, prev is not None, tuple(r for r in V.ROLES if r in ctx))


def assemble_example(cond: Cond, target, ref=None, ctx=None, prev=None,
                     max_len: int = 4096) -> Example | None:
    """Build one training/generation sequence. If it exceeds max_len, drop REF
    first, then PREV, then the oldest CTX role. Returns None if the target alone
    does not fit."""
    ctx = {r: t for r, t in (ctx or {}).items() if t is not None}
    ref = list(ref) if ref else None
    prev = list(prev) if prev else None
    ex = _compose(cond, target, ref, ctx, prev)
    if len(ex.tokens) > max_len and ref is not None:
        ref = None
        ex = _compose(cond, target, ref, ctx, prev)
    if len(ex.tokens) > max_len and prev is not None:
        prev = None
        ex = _compose(cond, target, ref, ctx, prev)
    while len(ex.tokens) > max_len and ctx:
        ctx.pop(next(r for r in V.ROLES if r in ctx))  # oldest = earliest role
        ex = _compose(cond, target, ref, ctx, prev)
    return ex if len(ex.tokens) <= max_len else None
