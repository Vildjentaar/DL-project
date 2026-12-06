"""Chunk generation pipeline with grammar-constrained decoding (S9).

Provides `generate_chunk` to produce validated MIDI events for a single (interval, role) unit,
honoring active role masks, dynamic token budgets, and optional key penalties.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch
from transformers import LogitsProcessorList

from ..tokens import vocab as V
from ..tokens.encode import Event, decode_bars
from .constrained import GrammarLogitsProcessor, TargetPitchRepetitionPenalty


def calculate_generation_budget(role: str, planned_bars: int) -> int:
    """Calculate an empirically grounded generation token budget.

    From the S7 audit:
      - Drums max ~97 tokens/bar (mean 28)
      - Bass max ~81 tokens/bar (mean 17)
      - Chords/rhythm can reach ~80-110 tokens/bar

    We allocate (bars * max_rate + safety_headroom) to prevent truncation.
    """
    rate = 100 if role in ("drums", "rhythm") else 85
    return max(350, planned_bars * rate + 150)


def generate_chunk(
    model,
    prompt_ids: torch.Tensor,
    role: str,
    planned_bars: int,
    temperature: float = 0.9,
    top_p: float = 0.9,
    repetition_penalty: Optional[float] = None,
    use_constraints: bool = True,
    key_tonic: Optional[int] = None,
    key_mode: Optional[str] = None,
    key_penalty: float = 0.0,
    device: str = "cuda",
) -> Tuple[List[Event], List[int]]:
    """Generate notes for a single chunk role.

    Returns:
      (decoded_events, generated_target_token_ids)
    """
    model.eval()
    if prompt_ids.ndim == 1:
        prompt_ids = prompt_ids[None]
    prompt_ids = prompt_ids.to(device)
    target_start = prompt_ids.shape[1]

    processors = LogitsProcessorList()
    if use_constraints:
        processors.append(
            GrammarLogitsProcessor(
                role=role,
                planned_bars=planned_bars,
                target_start=target_start,
                key_tonic=key_tonic,
                key_mode=key_mode,
                key_penalty=key_penalty,
            )
        )

    budget = calculate_generation_budget(role, planned_bars)
    rep_pen = repetition_penalty if repetition_penalty is not None else (1.18 if role == "lead" else 1.0)
    if rep_pen > 1.0:
        processors.append(TargetPitchRepetitionPenalty(target_start=target_start, penalty=rep_pen, recency_window=4))

    with torch.no_grad():
        with torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            out = model.generate(
                input_ids=prompt_ids,
                do_sample=True,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=1.0,
                max_new_tokens=budget,
                eos_token_id=V.EOS,
                pad_token_id=V.PAD,
                logits_processor=processors,
                use_cache=True,
            )

    gen_tokens = out[0, target_start:].tolist()
    if V.EOS in gen_tokens:
        gen_tokens = gen_tokens[:gen_tokens.index(V.EOS)]

    events, actual_bars = decode_bars(role, gen_tokens)
    return events, gen_tokens
