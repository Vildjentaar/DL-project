import random

import pytest

from songgen.data.build_tokens import quantize_notes
from songgen.tokens import vocab as V
from songgen.tokens.encode import (
    Cond, Event, assemble_example, decode_bars, encode_bars, normalize_events,
)


def random_events(role, n_bars, rng):
    evs = []
    for _ in range(rng.randint(0, 40)):
        if role == "drums":
            evs.append(Event(rng.randrange(n_bars), rng.randrange(16), rng.randrange(12), 0))
        else:
            evs.append(Event(rng.randrange(n_bars), rng.randrange(16),
                             rng.randrange(0, 128), rng.randint(1, 60)))
    return evs


def test_vocab_is_closed_and_compact():
    assert len(V.TOKENS) == len(set(V.TOKENS)) == V.VOCAB_SIZE == 170
    assert V.VOCAB_SIZE < 256
    assert all(V.TOK2ID[t] == i for i, t in enumerate(V.TOKENS))
    assert V.PAD == 0
    assert V.ROLE_RANGE["lead"] == (40, 95)
    assert V.ROLE_RANGE["rhythm"] == (40, 88)
    assert V.ROLE_RANGE["bass"] == (28, 67)
    # verify pitch range 40..95 is strictly within closed pitch token group
    for p in range(40, 96):
        assert V.in_group(V.pitch_id(p), "pitch")


def test_round_trip_1000_random_chunks():
    rng = random.Random(0)
    for _ in range(1000):
        role = rng.choice(V.ROLES)
        n_bars = rng.randint(1, 8)
        evs = random_events(role, n_bars, rng)
        toks = encode_bars(role, evs, n_bars)
        assert all(0 <= t < V.VOCAB_SIZE for t in toks)
        got, nb = decode_bars(role, toks)
        assert nb == n_bars
        assert got == normalize_events(role, evs, n_bars)
        assert encode_bars(role, got, n_bars) == toks  # stable under re-encoding


def test_chords_share_a_position_token():
    evs = [Event(0, 4, 60, 4), Event(0, 4, 64, 4), Event(0, 4, 67, 4)]
    toks = encode_bars("rhythm", evs, 1)
    assert sum(V.in_group(t, "pos") for t in toks) == 1
    assert sum(V.in_group(t, "pitch") for t in toks) == 3


def test_pitch_folding_and_duration_bucketing():
    ev = normalize_events("bass", [Event(0, 0, 100, 5)], 1)[0]
    assert 28 <= ev.value <= 67 and ev.value % 12 == 100 % 12
    assert ev.dur in V.DUR_BUCKETS and ev.dur in (4, 6)


@pytest.mark.parametrize("bad", [
    [V.BAR, V.pitch_id(60)],                               # pitch before any position
    [V.BAR, V.pos_id(3), V.pitch_id(60)],                  # pitch without duration
    [V.BAR, V.pos_id(3), V.pos_id(3)],                     # position not increasing
    [V.pos_id(0)],                                         # position before first BAR
])
def test_decode_rejects_malformed(bad):
    with pytest.raises(ValueError):
        decode_bars("lead", bad)


def make_cond(role="bass", n_bars=4):
    return Cond(role, "chorus", True, 0.9, 2, 3, "major", n_bars,
                {"drums": True, "bass": True, "rhythm": False, "lead": False})


def test_example_layout_and_loss_start():
    tgt = encode_bars("bass", [Event(0, 0, 40, 4)], 4)
    drums = encode_bars("drums", [Event(0, 0, 0, 0)], 4)
    ex = assemble_example(make_cond(), tgt, ref=tgt, ctx={"drums": drums}, prev=tgt[:3])
    t = ex.tokens
    assert t[0] == V.BOS and t[1] == V.COND
    assert t[ex.target_start - 1] == V.TGT and t[-1] == V.EOS
    assert t[ex.target_start:-1] == tgt
    assert V.REF in t and V.CTX in t and V.PREV in t
    assert ex.has_ref and ex.has_prev and ex.ctx_roles == ("drums",)


def test_overflow_drop_order_ref_then_prev_then_oldest_ctx():
    tgt = encode_bars("lead", [Event(0, 0, 70, 4)], 4)
    big = [V.BAR] * 300
    ctx = {"drums": big, "bass": big, "rhythm": big}
    cond = make_cond("lead")
    full = assemble_example(cond, tgt, ref=big, ctx=ctx, prev=big, max_len=4096)
    assert full.has_ref and full.has_prev and len(full.ctx_roles) == 3
    n = len(full.tokens)
    ex = assemble_example(cond, tgt, ref=big, ctx=ctx, prev=big, max_len=n - 1)
    assert not ex.has_ref and ex.has_prev and len(ex.ctx_roles) == 3
    ex = assemble_example(cond, tgt, ref=big, ctx=ctx, prev=big, max_len=n - 302)
    assert not ex.has_ref and not ex.has_prev and len(ex.ctx_roles) == 3
    ex = assemble_example(cond, tgt, ref=big, ctx=ctx, prev=big, max_len=n - 302 - 301)
    assert ex.ctx_roles == ("bass", "rhythm")  # oldest (drums) dropped first
    assert assemble_example(cond, tgt, max_len=10) is None  # target alone overflows


class N:
    def __init__(self, start, end, pitch):
        self.start, self.end, self.pitch = start, end, pitch


def test_quantize_notes_to_sixteenth_grid():
    edges = [0.0, 2.0, 4.0]  # 2 s bars -> a 16th is 0.125 s
    got = quantize_notes([N(0.0, 0.5, 60), N(2.26, 2.5, 62), N(1.99, 2.2, 64)], edges, False, 2)
    assert got[0][0] == Event(0, 0, 62, 4)
    assert Event(1, 0, 66, 2) in got[1]           # 1.99 s rounds up into the next bar
    assert got[1][0].pos in (0, 2)
    drums = quantize_notes([N(0.0, 0.1, 36)], edges, True, 5)
    assert drums[0][0].value == 0 and drums[0][0].dur >= 1  # kick class, never transposed
