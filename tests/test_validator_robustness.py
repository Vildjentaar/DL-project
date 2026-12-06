"""Adversarial and robustness tests for REMI validators and decoders.

Ensures that decode_bars and diagnose_generation independently detect and reject
corrupted, malformed, or out-of-order token streams.
"""

import pytest
from songgen.tokens import vocab as V
from songgen.tokens.encode import decode_bars
from songgen.eval.failure_analysis import diagnose_generation


def test_missing_duration_at_eof():
    # BAR -> POS_0 -> PITCH_40 -> EOS (missing DUR)
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.EOS]
    with pytest.raises(ValueError, match="pitch without duration"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "MISSING_DURATION"


def test_pitch_followed_by_pos_without_dur():
    # BAR -> POS_0 -> PITCH_40 -> POS_4 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.pos_id(4), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="pitch without duration"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "MISSING_DURATION"


def test_pitch_followed_by_bar_without_dur():
    # BAR -> POS_0 -> PITCH_40 -> BAR -> POS_0 -> PITCH_40 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="pitch without duration"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 2, toks)
    assert status == "MISSING_DURATION"


def test_pitch_followed_by_another_pitch():
    # BAR -> POS_0 -> PITCH_40 -> PITCH_45 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.pitch_id(45), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="pitch without duration"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "MISSING_DURATION"


def test_duration_without_pitch():
    # BAR -> POS_0 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(0), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="unexpected token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "OTHER_SYNTAX_ERROR"


def test_non_monotonic_positions():
    # BAR -> POS_8 -> PITCH_40 -> DUR_4 -> POS_4 (rewind!) -> PITCH_40 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(8), V.pitch_id(40), V.dur_id(4), V.pos_id(4), V.pitch_id(40), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="bad position token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "NON_MONOTONIC_POS"


def test_duplicate_position_token():
    # BAR -> POS_4 -> PITCH_40 -> DUR_4 -> POS_4 -> PITCH_42 -> DUR_4 -> EOS
    toks = [V.BAR, V.pos_id(4), V.pitch_id(40), V.dur_id(4), V.pos_id(4), V.pitch_id(42), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="bad position token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "NON_MONOTONIC_POS"


def test_descending_chord_pitches():
    # At same position POS_0: PITCH_50 followed by PITCH_40 (descending order)
    toks = [V.BAR, V.pos_id(0), V.pitch_id(50), V.dur_id(4), V.pitch_id(40), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="bad pitch token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "NON_MONOTONIC_POS"


def test_pitch_emitted_before_pos():
    # BAR -> PITCH_40 -> DUR_4 -> EOS (no POS emitted!)
    toks = [V.BAR, V.pitch_id(40), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="bad pitch token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "PITCH_BEFORE_POS"


def test_token_emitted_before_initial_bar():
    # POS_0 -> BAR -> ...
    toks = [V.pos_id(0), V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="bad position token"):
        decode_bars("bass", toks[:-1])

    status, msg, _ = diagnose_generation("bass", 1, toks)
    assert status == "PITCH_BEFORE_POS"


def test_cross_role_contamination():
    # Drum class in bass role
    toks_bass = [V.BAR, V.pos_id(0), V.drum_id(1), V.EOS]
    with pytest.raises(ValueError, match="unexpected token"):
        decode_bars("bass", toks_bass[:-1])
    status, _, _ = diagnose_generation("bass", 1, toks_bass)
    assert status == "ILLEGAL_ROLE_TOKEN"

    # Pitch in drum role
    toks_drum = [V.BAR, V.pos_id(0), V.pitch_id(60), V.dur_id(4), V.EOS]
    with pytest.raises(ValueError, match="unexpected token"):
        decode_bars("drums", toks_drum[:-1])
    status, _, _ = diagnose_generation("drums", 1, toks_drum)
    assert status == "ILLEGAL_ROLE_TOKEN"


def test_bar_count_mismatch_under():
    # Planned 4 bars, but generated 3 bars
    toks = []
    for _ in range(3):
        toks += [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4)]
    toks.append(V.EOS)

    events, nb = decode_bars("bass", toks[:-1])
    assert nb == 3

    status, msg, actual = diagnose_generation("bass", 4, toks)
    assert status == "BAR_COUNT_MISMATCH"
    assert actual == 3


def test_bar_count_mismatch_over():
    # Planned 2 bars, but generated 3 bars
    toks = []
    for _ in range(3):
        toks += [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4)]
    toks.append(V.EOS)

    events, nb = decode_bars("bass", toks[:-1])
    assert nb == 3

    status, msg, actual = diagnose_generation("bass", 2, toks)
    assert status == "BAR_COUNT_MISMATCH"
    assert actual == 3


def test_truncated_no_eos():
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4)]  # No EOS
    status, msg, actual = diagnose_generation("bass", 1, toks)
    assert status == "TRUNCATED_NO_EOS"


def test_empty_generation():
    status, _, _ = diagnose_generation("bass", 1, [])
    assert status == "EMPTY_GENERATION"

    status, _, _ = diagnose_generation("bass", 1, [V.EOS])
    assert status == "EMPTY_GENERATION"


def test_dangling_final_bar_rejected():
    # Sequence with 2 BAR tokens, but second bar is completely empty: BAR POS_0 PITCH DUR BAR EOS
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4), V.BAR, V.EOS]
    status, msg, _ = diagnose_generation("bass", 2, toks)
    assert status == "PREMATURE_TERMINATION"
    assert "Dangling BAR" in msg or "no events" in msg


def test_trailing_position_without_note_rejected():
    # Sequence where final bar starts position but never plays a note before EOS
    toks = [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4), V.BAR, V.pos_id(0), V.EOS]
    # 1. decode_bars must reject trailing position
    with pytest.raises(ValueError, match="trailing position"):
        decode_bars("bass", toks[:-1])
    with pytest.raises(ValueError, match="trailing position"):
        decode_bars("bass", toks)

    # 2. diagnose_generation must classify as PREMATURE_TERMINATION
    status, msg, _ = diagnose_generation("bass", 2, toks)
    assert status == "PREMATURE_TERMINATION"
    assert "Trailing position" in msg or "no events" in msg


def test_empty_intermediate_bar_rejected():
    # BAR BAR POS_0 PITCH DUR EOS (bar 0 has no notes)
    toks = [V.BAR, V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4), V.EOS]
    status, msg, _ = diagnose_generation("bass", 2, toks)
    assert status == "PREMATURE_TERMINATION"
    assert "contain no events" in msg
