"""Systematic benchmark of decoding repetition penalties and motif continuation for lead guitar.

Compares penalties (1.00, 1.10, 1.18, 1.25) across:
1. Cold start (no REF, no PREV)
2. Motif Continuation (supplied REF motif in prompt)
Evaluates:
- Consecutive repeated-note run lengths (looping detection)
- Pitch diversity (unique pitch count per 8 bars)
- Note density (notes per bar)
- Motif retention rate (does the model actually play the motif pitches when REF is present?)
- Prompt contamination check (does the penalty wrongly suppress prompt motif notes?)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pretty_midi
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from songgen.model.build import build_model
from songgen.model.constrained import GrammarLogitsProcessor
from songgen.tokens import vocab as V
from songgen.tokens.encode import Cond, Event, cond_tokens, decode_bars, encode_bars

# Custom LogitsProcessor that applies repetition penalty ONLY to pitches in the generated target
class TargetPitchRepetitionPenalty(LogitsProcessor):
    def __init__(self, target_start: int, penalty: float = 1.18, recency_window: Optional[int] = None):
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


def max_consecutive_repeats(pitches: List[int]) -> int:
    if not pitches:
        return 0
    max_rep = cur_rep = 1
    for i in range(1, len(pitches)):
        if pitches[i] == pitches[i - 1]:
            cur_rep += 1
            max_rep = max(max_rep, cur_rep)
        else:
            cur_rep = 1
    return max_rep


def generate_with_penalty(
    model,
    prompt_tokens: List[int],
    planned_bars: int,
    penalty_method: str,  # 'none', 'hf_standard', 'target_only', 'target_recency'
    penalty_value: float,
    temperature: float = 0.85,
    top_p: float = 0.90,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[List[Event], List[int]]:
    torch.manual_seed(seed)
    prompt = torch.tensor([prompt_tokens], dtype=torch.long).to(device)
    target_start = len(prompt_tokens)

    processors = LogitsProcessorList()
    processors.append(GrammarLogitsProcessor(role="lead", planned_bars=planned_bars, target_start=target_start))

    if penalty_method == "target_only" and penalty_value > 1.0:
        processors.append(TargetPitchRepetitionPenalty(target_start, penalty=penalty_value, recency_window=None))
    elif penalty_method == "target_recency" and penalty_value > 1.0:
        processors.append(TargetPitchRepetitionPenalty(target_start, penalty=penalty_value, recency_window=4))

    hf_rep_pen = penalty_value if penalty_method == "hf_standard" else 1.0

    with torch.no_grad():
        out = model.generate(
            input_ids=prompt,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=hf_rep_pen,
            max_new_tokens=400,
            eos_token_id=V.EOS,
            pad_token_id=V.PAD,
            logits_processor=processors,
            use_cache=True,
        )

    gen = out[0, target_start:].tolist()
    if V.EOS in gen:
        gen = gen[:gen.index(V.EOS)]
    events, nb = decode_bars("lead", gen)
    return events, gen


def run_benchmark():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading lead guitar checkpoint on {device}...")
    ckpt = torch.load("data/runs/guitar_lead_v1/best.pt", map_location=device, weights_only=False)
    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Pre-generate or load standard drums + bass context (8 bars, C minor, 120 BPM)
    drum_evs = [Event(b, p, c, 0) for b in range(8) for p, c in [(0, 0), (4, 1), (8, 0), (12, 1), (2, 3), (6, 3), (10, 3), (14, 3)]]
    bass_evs = [Event(b, p, v, 4) for b in range(8) for p, v in [(0, 36), (4, 36), (8, 38), (12, 35)]]
    drum_toks = encode_bars("drums", drum_evs, 8)
    bass_toks = encode_bars("bass", bass_evs, 8)

    # A clear 2-bar melodic lead motif for the continuation test (C4, Eb4, G4, F4)
    motif_evs = [Event(0, 0, 60, 4), Event(0, 4, 63, 4), Event(0, 8, 67, 8), Event(1, 0, 65, 8)]
    motif_toks = encode_bars("lead", motif_evs, 2)
    motif_pitches = {60, 63, 67, 65}

    styles = [
        {"name": "moderate_verse_8bar", "label": "verse", "intensity": 0.50, "density": 2, "bpm": 115.0},
        {"name": "lyrical_chorus_8bar", "label": "chorus", "intensity": 0.70, "density": 3, "bpm": 125.0},
        {"name": "mellow_intro_4bar", "label": "intro", "intensity": 0.35, "density": 1, "bpm": 100.0},
    ]

    penalties = [1.00, 1.10, 1.18, 1.25]
    methods = ["hf_standard", "target_only", "target_recency"]
    seeds = [42, 107, 256, 389, 512]

    results = []

    print("\nRunning decoding benchmarks across cold-start and continuation modes...")
    for mode in ["cold_start", "continuation"]:
        has_ref = (mode == "continuation")
        print(f"\n==================== MODE: {mode.upper()} ====================")

        for method in methods:
            for pen in penalties:
                if pen == 1.00 and method != "hf_standard":
                    continue  # pen=1.0 is identical across methods

                run_stats = {
                    "mode": mode,
                    "method": method,
                    "penalty": pen,
                    "notes_per_bar": [],
                    "unique_pitches": [],
                    "max_consecutive_repeats": [],
                    "motif_notes_matched": [],
                }

                for s_idx, style in enumerate(styles):
                    n_bars = 4 if "4bar" in style["name"] else 8
                    active_mask = {"drums": True, "bass": True, "rhythm": False, "lead": True}
                    cond = Cond(
                        role="lead",
                        label=style["label"],
                        first=True,
                        intensity=style["intensity"],
                        density_bucket=style["density"],
                        tempo_bucket=2,
                        mode="minor",
                        n_bars=n_bars,
                        mask=active_mask,
                    )

                    ctx_tokens = [V.CTX, V.role_id("drums")] + drum_toks[:100] + [V.role_id("bass")] + bass_toks[:50]
                    prompt = [V.BOS] + cond_tokens(cond, has_ref=has_ref, has_prev=False)
                    if has_ref:
                        prompt += [V.REF] + motif_toks
                    prompt += ctx_tokens + [V.TGT]

                    for seed in seeds:
                        evs, gen_tokens = generate_with_penalty(
                            model=model,
                            prompt_tokens=prompt,
                            planned_bars=n_bars,
                            penalty_method=method if pen > 1.0 else "none",
                            penalty_value=pen,
                            seed=seed + s_idx * 13,
                            device=device,
                        )

                        pitches = [e.value for e in evs]
                        npb = len(evs) / n_bars
                        uniq = len(set(pitches))
                        max_rep = max_consecutive_repeats(pitches)

                        matched = sum(1 for p in pitches if p in motif_pitches) if has_ref else 0

                        run_stats["notes_per_bar"].append(npb)
                        run_stats["unique_pitches"].append(uniq)
                        run_stats["max_consecutive_repeats"].append(max_rep)
                        if has_ref:
                            run_stats["motif_notes_matched"].append(matched / max(1, len(pitches)))

                avg_npb = np.mean(run_stats["notes_per_bar"])
                avg_uniq = np.mean(run_stats["unique_pitches"])
                avg_max_rep = np.mean(run_stats["max_consecutive_repeats"])
                motif_pct = np.mean(run_stats["motif_notes_matched"]) if has_ref else 0.0

                label_str = f"{method:<14} pen={pen:.2f}"
                print(f"  {label_str:<22} | Notes/Bar: {avg_npb:4.1f} | Unique Pitches: {avg_uniq:4.1f} | "
                      f"Max Consecutive Reps: {avg_max_rep:4.1f} | "
                      + (f"Motif Match: {motif_pct:.1%}" if has_ref else ""))

                results.append({
                    "mode": mode,
                    "method": method,
                    "penalty": pen,
                    "avg_notes_per_bar": round(float(avg_npb), 2),
                    "avg_unique_pitches": round(float(avg_uniq), 2),
                    "avg_max_consecutive_repeats": round(float(avg_max_rep), 2),
                    "motif_match_rate": round(float(motif_pct), 3) if has_ref else None,
                })

    Path("exports/decoding_benchmark.json").write_text(json.dumps(results, indent=2))
    print("\nBenchmark complete. Saved to exports/decoding_benchmark.json")


if __name__ == "__main__":
    run_benchmark()
