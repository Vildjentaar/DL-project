"""Unit tests for GrammarLogitsProcessor and GrammarState FSM (S9)."""

import pytest
import torch
import numpy as np

from songgen.tokens import vocab as V
from songgen.tokens.encode import decode_bars
from songgen.eval.failure_analysis import diagnose_generation
from songgen.model.constrained import GrammarState, GrammarLogitsProcessor, FSMState


def test_initial_state_requires_bar():
    state = GrammarState(role="bass", planned_bars=4, target_start=0)
    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    allowed_ids = torch.nonzero(mask).squeeze(-1).tolist()
    assert allowed_ids == [V.BAR], f"Expected only BAR initially, got {allowed_ids}"


def test_pitch_requires_duration():
    state = GrammarState(role="bass", planned_bars=4, target_start=0)
    state.update(V.BAR)
    state.update(V.pos_id(0))
    state.update(V.pitch_id(40))  # bass pitch
    assert state.fsm_state == FSMState.AWAITING_DUR

    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    allowed_ids = torch.nonzero(mask).squeeze(-1).tolist()
    dur_lo, dur_hi = V.GROUPS["dur"]
    expected = list(range(dur_lo, dur_hi))
    assert allowed_ids == expected, "Strictly duration tokens must be allowed after pitch"


def test_early_eos_is_forbidden():
    for role in ["drums", "bass"]:
        state = GrammarState(role=role, planned_bars=4, target_start=0)
        state.update(V.BAR)  # Bar 1
        state.update(V.pos_id(0))
        if role == "drums":
            state.update(V.drum_id(0))
        else:
            state.update(V.pitch_id(40))
            state.update(V.dur_id(4))

        mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
        assert not mask[V.EOS].item(), f"EOS must be strictly forbidden during bar 1/4 for {role}"


def test_excess_bar_is_forbidden():
    for role in ["drums", "bass"]:
        state = GrammarState(role=role, planned_bars=2, target_start=0)
        state.update(V.BAR)  # Bar 1
        state.update(V.pos_id(0))
        if role == "drums":
            state.update(V.drum_id(0))
        else:
            state.update(V.pitch_id(40))
            state.update(V.dur_id(4))

        state.update(V.BAR)  # Bar 2 (final bar)
        state.update(V.pos_id(0))
        if role == "drums":
            state.update(V.drum_id(0))
        else:
            state.update(V.pitch_id(40))
            state.update(V.dur_id(4))

        mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
        assert not mask[V.BAR].item(), "BAR must be strictly forbidden in the final bar (bar 2/2)"
        assert mask[V.EOS].item(), "EOS must be permitted at legal boundary in final bar"


def test_final_bar_eos_forbidden_at_bar_open():
    """Entering the final bar must NOT allow immediate EOS (which would create an empty final bar)."""
    state = GrammarState(role="bass", planned_bars=2, target_start=0)
    state.update(V.BAR)  # Bar 1
    state.update(V.pos_id(0))
    state.update(V.pitch_id(40))
    state.update(V.dur_id(4))

    state.update(V.BAR)  # Bar 2 starts (BAR_OPEN)
    assert state.fsm_state == FSMState.BAR_OPEN
    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    assert not mask[V.EOS].item(), "EOS must be strictly forbidden upon entering the final bar (BAR_OPEN)"
    assert not mask[V.BAR].item(), "BAR must be strictly forbidden in the final bar"


def test_final_bar_eos_forbidden_at_pos_before_note():
    """At position in the final bar, EOS is forbidden until a note has been played."""
    state = GrammarState(role="bass", planned_bars=2, target_start=0)
    state.update(V.BAR)  # Bar 1
    state.update(V.pos_id(0))
    state.update(V.pitch_id(40))
    state.update(V.dur_id(4))

    state.update(V.BAR)  # Bar 2
    state.update(V.pos_id(0))  # AT_POS
    assert state.fsm_state == FSMState.AT_POS
    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    assert not mask[V.EOS].item(), "EOS must be strictly forbidden at AT_POS before any note is emitted in final bar"


def test_final_bar_boundary_converts_bar_to_eos():
    """LogitsProcessor must fold probability mass of BAR into EOS at legal final bar boundary."""
    processor = GrammarLogitsProcessor(role="bass", planned_bars=1, target_start=0)
    seq = [V.BAR, V.pos_id(0), V.pitch_id(40), V.dur_id(4)]
    input_ids = torch.tensor([seq], dtype=torch.long)
    raw_scores = torch.zeros((1, V.VOCAB_SIZE), dtype=torch.float32)
    raw_scores[0, V.BAR] = 10.0  # model strongly wants to emit BAR
    raw_scores[0, V.EOS] = 2.0

    scores = processor(input_ids, raw_scores)
    assert scores[0, V.BAR] == -float("inf"), "BAR must be masked to -inf in final bar"
    assert scores[0, V.EOS] >= 10.0, "BAR score must be folded into EOS"


def test_drum_role_disallows_pitch_tokens():
    state = GrammarState(role="drums", planned_bars=4, target_start=0)
    state.update(V.BAR)
    state.update(V.pos_id(0))
    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    p_lo, p_hi = V.GROUPS["pitch"]
    assert not mask[p_lo:p_hi].any().item(), "Drums must not allow pitch tokens"


def test_bass_role_disallows_drum_tokens():
    state = GrammarState(role="bass", planned_bars=4, target_start=0)
    state.update(V.BAR)
    state.update(V.pos_id(0))
    mask = state.get_allowed_token_mask(V.VOCAB_SIZE, torch.device("cpu"))
    d_lo, d_hi = V.GROUPS["drum"]
    assert not mask[d_lo:d_hi].any().item(), "Bass must not allow drum tokens"


def test_random_logits_generation_always_valid():
    """Generates 50 sequences using completely random logits constrained by GrammarLogitsProcessor.
    All 50 must produce strictly valid REMI output with exact bar count and zero syntax errors.
    """
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)

    roles = ["drums", "bass"]
    bar_counts = [2, 4, 8]

    for role in roles:
        for n_bars in bar_counts:
            for trial in range(10):
                processor = GrammarLogitsProcessor(role=role, planned_bars=n_bars, target_start=0)
                seq = []
                max_steps = n_bars * 120

                for step in range(max_steps):
                    input_ids = torch.tensor([seq], dtype=torch.long) if seq else torch.empty((1, 0), dtype=torch.long)
                    # Completely random scores across vocab
                    raw_scores = torch.randn((1, V.VOCAB_SIZE), dtype=torch.float32)
                    scores = processor(input_ids, raw_scores)

                    probs = torch.softmax(scores[0], dim=-1)
                    # Sample from valid distribution
                    next_tok = torch.multinomial(probs, num_samples=1).item()
                    seq.append(next_tok)

                    if next_tok == V.EOS:
                        break

                # Strip EOS for validation
                assert seq[-1] == V.EOS, f"Trial {trial} for {role} {n_bars} bars did not terminate with EOS within {max_steps} steps"
                gen_no_eos = seq[:-1]

                # 1. Test standard decoder
                events, decoded_bars = decode_bars(role, gen_no_eos)
                assert decoded_bars == n_bars, f"Expected {n_bars} bars, decoded {decoded_bars}"

                # 2. Test diagnostic validator
                status, msg, actual_bars = diagnose_generation(role, n_bars, seq)
                assert status == "SYNTACTIC_SUCCESS", f"Failed validation: {status} - {msg}"
                assert actual_bars == n_bars


def test_target_pitch_repetition_penalty():
    from songgen.model.constrained import TargetPitchRepetitionPenalty

    p_60 = V.pitch_id(60)
    p_64 = V.pitch_id(64)
    p_67 = V.pitch_id(67)

    # Prompt contains pitch 60 in REF (indices 0..3)
    prompt_tokens = [V.BOS, V.REF, p_60, V.TGT]
    target_start = 4

    # 1. Before target emits pitch 60: penalty must NOT affect prompt pitch 60
    processor = TargetPitchRepetitionPenalty(target_start=target_start, penalty=1.20)
    input_ids = torch.tensor([prompt_tokens], dtype=torch.long)
    scores = torch.full((1, V.VOCAB_SIZE), 10.0, dtype=torch.float32)
    processed = processor(input_ids, scores.clone())
    # Pitch 60 was in prompt, so it MUST NOT be penalized
    assert torch.isclose(processed[0, p_60], scores[0, p_60]), "Prompt pitch was incorrectly penalized"

    # 2. After target emits pitch 64: pitch 64 must be penalized, but not 60 or 67
    target_tokens = [V.BAR, V.pos_id(0), p_64, V.dur_id(3)]
    full_seq = prompt_tokens + target_tokens
    input_ids = torch.tensor([full_seq], dtype=torch.long)
    processed = processor(input_ids, scores.clone())
    assert processed[0, p_64] < scores[0, p_64], "Target pitch was not penalized"
    assert torch.isclose(processed[0, p_64], torch.tensor(10.0 / 1.20)), "Penalty calculation incorrect"
    assert torch.isclose(processed[0, p_60], scores[0, p_60]), "Prompt pitch must remain unaffected"
    assert torch.isclose(processed[0, p_67], scores[0, p_67]), "Unseen target pitch must remain unaffected"


