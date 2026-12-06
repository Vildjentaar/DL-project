"""Grammar-constrained logits processor for REMI tokens (S9).

Implements an explicit finite-state machine over generated target tokens:
- Prevents early termination (EOS is strictly forbidden before planned N bars are completed).
- Prevents excess bars (BAR is forbidden once bar N has started; attempts to start bar N+1
  are routed to EOS at legal bar boundaries).
- Ensures correct final-bar generation (notes, chords, positions in bar N are generated
  normally; EOS is never prematurely forced upon entering bar N).
- Enforces REMI micro-syntax:
    * Positions monotonic increasing within each bar.
    * Every pitch token must be immediately followed by a duration token.
    * In pitched roles: chords at the same position must have strictly ascending pitch.
    * In drum role: simultaneous drum classes at the same position must have strictly ascending class IDs.
    * No cross-role token contamination (e.g., drum tokens forbidden in bass).
- Optional soft penalty for out-of-key pitch classes.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Optional, Set
import torch
from transformers import LogitsProcessor

from ..tokens import vocab as V


class FSMState(Enum):
    """Explicit structural states of the REMI generation stream."""
    BEFORE_FIRST_BAR = auto()   # Must emit initial BAR
    BAR_OPEN = auto()           # Just emitted BAR, awaiting first position or empty-bar advance
    AT_POS = auto()             # Emitted POS_p, awaiting note/drum or position advance
    AWAITING_DUR = auto()       # Emitted PITCH, strictly awaiting DUR token
    AFTER_NOTE = auto()         # Finished note/drum, can play chord stack, advance POS, or advance/close BAR
    TERMINATED = auto()         # Emitted EOS


class GrammarState:
    """State tracking for a single sequence generation."""

    def __init__(self, role: str, planned_bars: int, target_start: int):
        self.role = role
        self.planned_bars = planned_bars
        self.target_start = target_start

        # Structural tracking
        self.fsm_state = FSMState.BEFORE_FIRST_BAR
        self.current_bar = 0                    # 1-indexed count of BAR tokens encountered
        self.current_pos: Optional[int] = None   # 0..15 inside current bar
        self.last_pitch_or_drum: Optional[int] = None  # for chord stacks / simultaneous hits
        self.notes_in_current_bar: int = 0

    def update(self, next_token: int) -> None:
        """Advance the finite state machine given the newly emitted token."""
        if next_token == V.BAR:
            self.current_bar += 1
            self.current_pos = None
            self.last_pitch_or_drum = None
            self.notes_in_current_bar = 0
            self.fsm_state = FSMState.BAR_OPEN

        elif V.in_group(next_token, "pos"):
            self.current_pos = V.pos_of(next_token)
            self.last_pitch_or_drum = None
            self.fsm_state = FSMState.AT_POS

        elif self.role == "drums" and V.in_group(next_token, "drum"):
            self.last_pitch_or_drum = V.drum_of(next_token)
            self.notes_in_current_bar += 1
            self.fsm_state = FSMState.AFTER_NOTE

        elif self.role != "drums" and V.in_group(next_token, "pitch"):
            self.last_pitch_or_drum = V.pitch_of(next_token)
            self.fsm_state = FSMState.AWAITING_DUR

        elif self.role != "drums" and V.in_group(next_token, "dur"):
            self.notes_in_current_bar += 1
            self.fsm_state = FSMState.AFTER_NOTE

        elif next_token == V.EOS:
            self.fsm_state = FSMState.TERMINATED

    def get_allowed_token_mask(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        """Returns a boolean 1D tensor [vocab_size] where True = allowed next token."""
        allowed = torch.zeros(vocab_size, dtype=torch.bool, device=device)

        # 1. Before first BAR: MUST emit BAR
        if self.fsm_state == FSMState.BEFORE_FIRST_BAR:
            allowed[V.BAR] = True
            return allowed

        if self.fsm_state == FSMState.TERMINATED:
            allowed[V.EOS] = True
            return allowed

        # 2. Strict duration requirement: after a pitch token, MUST emit DUR
        if self.fsm_state == FSMState.AWAITING_DUR:
            dur_lo, dur_hi = V.GROUPS["dur"]
            allowed[dur_lo:dur_hi] = True
            return allowed

        # 3. Bar open (no position yet): MUST emit a position token POS_p (no empty bars)
        if self.fsm_state == FSMState.BAR_OPEN:
            pos_lo, pos_hi = V.GROUPS["pos"]
            allowed[pos_lo:pos_hi] = True
            # EOS and BAR are strictly forbidden here (every bar must have positions/events)
            return allowed

        # 4. At a position (AT_POS or AFTER_NOTE)
        # Note / Drum emissions:
        if self.role == "drums":
            drum_lo, drum_hi = V.GROUPS["drum"]
            if self.last_pitch_or_drum is None:
                # First drum hit at this pos: any drum class
                allowed[drum_lo:drum_hi] = True
            else:
                # Simultaneous drum hit: must be strictly ascending class index
                for c in range(self.last_pitch_or_drum + 1, len(V.DRUM_CLASSES)):
                    allowed[V.drum_id(c)] = True
        else:
            p_lo, p_hi = V.ROLE_RANGE[self.role]
            if self.last_pitch_or_drum is None:
                # First pitch at this pos: any pitch in role register
                for p in range(p_lo, p_hi + 1):
                    allowed[V.pitch_id(p)] = True
            else:
                # Ascending chord stack: strictly higher pitch in role register
                for p in range(max(p_lo, self.last_pitch_or_drum + 1), p_hi + 1):
                    allowed[V.pitch_id(p)] = True

        # Position advances: can advance to any strictly higher position in the bar
        # ONLY allowed once a note has been completed at the current position (AFTER_NOTE)
        if self.fsm_state == FSMState.AFTER_NOTE and self.current_pos is not None:
            pos_lo, pos_hi = V.GROUPS["pos"]
            for p in range(self.current_pos + 1, V.N_POS):
                allowed[V.pos_id(p)] = True

        # Bar transitions and termination:
        # ONLY allowed once a note has been completed in the current bar (AFTER_NOTE)
        if self.fsm_state == FSMState.AFTER_NOTE and self.notes_in_current_bar >= 1:
            if self.current_bar < self.planned_bars:
                # Advance to next bar
                allowed[V.BAR] = True
            else:
                # Reached planned bars: BAR is forbidden (prevents excess bars).
                # EOS is permitted at legal note boundary in the final bar.
                allowed[V.EOS] = True

        return allowed


class GrammarLogitsProcessor(LogitsProcessor):
    """LogitsProcessor enforcing the REMI grammar state machine during generation."""

    def __init__(
        self,
        role: str,
        planned_bars: int,
        target_start: int,
        key_tonic: Optional[int] = None,
        key_mode: Optional[str] = None,
        key_penalty: float = 0.0,
    ):
        self.role = role
        self.planned_bars = planned_bars
        self.target_start = target_start
        self.key_tonic = key_tonic
        self.key_mode = key_mode
        self.key_penalty = key_penalty

        self.state = GrammarState(role, planned_bars, target_start)
        self._last_seq_len = target_start

        # Precompute in-key pitch mask if key penalty is enabled
        self._out_of_key_pitches: Set[int] = set()
        if key_penalty > 0 and key_tonic is not None and key_mode is not None and role != "drums":
            major_intervals = {0, 2, 4, 5, 7, 9, 11}
            minor_intervals = {0, 2, 3, 5, 7, 8, 10}
            scale = major_intervals if key_mode == "major" else minor_intervals
            in_key_pcs = {(key_tonic + iv) % 12 for iv in scale}
            p_lo, p_hi = V.ROLE_RANGE[role]
            for p in range(p_lo, p_hi + 1):
                if (p % 12) not in in_key_pcs:
                    self._out_of_key_pitches.add(V.pitch_id(p))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """input_ids: [batch_size, seq_len], scores: [batch_size, vocab_size]."""
        seq = input_ids[0].tolist()

        # Catch up state machine with any newly generated tokens
        while self._last_seq_len < len(seq):
            tok = seq[self._last_seq_len]
            self.state.update(tok)
            self._last_seq_len += 1

        device = scores.device
        allowed_mask = self.state.get_allowed_token_mask(scores.shape[-1], device)

        # Boundary folding: if in the final bar, model intent to emit BAR (starting bar N+1)
        # is a bar-boundary transition that legally corresponds to EOS.
        if self.state.current_bar >= self.planned_bars and allowed_mask[V.EOS]:
            # Transfer probability mass of BAR to EOS if BAR was favored
            scores[0, V.EOS] = torch.maximum(scores[0, V.EOS], scores[0, V.BAR])

        # Mask disallowed tokens with -inf
        scores[0, ~allowed_mask] = -float("inf")

        # Apply soft out-of-key penalty if configured
        if self.key_penalty > 0 and self._out_of_key_pitches:
            for p_tok in self._out_of_key_pitches:
                if allowed_mask[p_tok]:
                    scores[0, p_tok] -= self.key_penalty

        return scores


class TargetPitchRepetitionPenalty(LogitsProcessor):
    """Applies repetition penalty strictly to pitch tokens emitted within the generated target.

    Crucially avoids penalizing pitches in prompt conditioning (BOS, COND, REF, CTX, PREV),
    which preserves motif continuation and accompaniment alignment.
    Optionally restricts penalty to a recent window of notes (recency_window).
    """

    def __init__(self, target_start: int, penalty: float = 1.18, recency_window: Optional[int] = 4):
        self.target_start = target_start
        self.penalty = penalty
        self.recency_window = recency_window

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.penalty <= 1.0:
            return scores
        seq = input_ids[0].tolist()
        target_tokens = seq[self.target_start:]
        pitches = [t for t in target_tokens if V.in_group(t, "pitch")]
        if not pitches:
            return scores

        if self.recency_window is not None:
            pitches = pitches[-self.recency_window:]

        seen_pitches = set(pitches)
        for p_tok in seen_pitches:
            if scores[0, p_tok] > 0:
                scores[0, p_tok] /= self.penalty
            else:
                scores[0, p_tok] *= self.penalty
        return scores

