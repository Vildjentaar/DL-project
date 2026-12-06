"""Matched audio evaluation pipeline for drum and bass generation.

Generates paired drum and bass tracks for the exact same song chunks with known alignment and timing.
Renders individual and mixdown WAV audio files, and analyzes musical coherence:
- Downbeat locking (kick and bass attack synchronization)
- Scale/key conformance (percentage of in-key bass pitch classes)
- Backbeat consistency (snare on beats 2 and 4, hi-hat pulse continuity)

Usage:
  python -m songgen.eval.matched_audio --checkpoint data/runs/drums_bass_v1/best.pt --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from transformers import LogitsProcessorList

from ..tokens import vocab as V
from ..tokens.dataset import ChunkRoleDataset
from ..tokens.encode import Event, decode_bars
from ..model.build import build_model
from ..model.generate import calculate_generation_budget
from ..model.constrained import GrammarLogitsProcessor
from ..render.synth import render_events_to_wav, render_multitrack_to_wav

# Target evaluation chunks with known alignment
MATCHED_TARGETS = [
    {
        "name": "verse_8bars",
        "song_id": "883/Chiuditi_nel_cesso.1.mid",
        "chunk_idx": 2,
        "n_bars": 8,
        "label": "verse",
        "tempo": 120.0,
        "key_mode": "major",
        "key_tonic": 0,  # C major
    },
    {
        "name": "chorus_8bars",
        "song_id": "883/Chiuditi_nel_cesso.1.mid",
        "chunk_idx": 7,
        "n_bars": 8,
        "label": "chorus",
        "tempo": 120.0,
        "key_mode": "major",
        "key_tonic": 0,  # C major
    },
]


def evaluate_musical_coherence(drums_events: List[Event], bass_events: List[Event], n_bars: int) -> dict:
    """Analyze musical locking, groove consistency, and key conformance."""
    # 1. Kick drum downbeat locking
    kick_positions = {(e.bar, e.pos) for e in drums_events if e.value == 0}
    bass_positions = {(e.bar, e.pos) for e in bass_events}

    downbeat_kicks = sum(1 for b in range(n_bars) if (b, 0) in kick_positions)
    downbeat_bass = sum(1 for b in range(n_bars) if (b, 0) in bass_positions)
    downbeat_locked = sum(1 for b in range(n_bars) if (b, 0) in kick_positions and (b, 0) in bass_positions)

    # General onset coincidence (any simultaneous kick + bass attack)
    shared_attacks = len(kick_positions.intersection(bass_positions))
    total_kicks = len(kick_positions)

    # 2. Snare backbeat consistency (standard 4/4 snare on beat 2 = pos 4, beat 4 = pos 12)
    snare_hits = [(e.bar, e.pos) for e in drums_events if e.value == 1]
    snare_on_backbeat = sum(1 for (b, p) in snare_hits if p in (4, 12))
    backbeat_rate = snare_on_backbeat / len(snare_hits) if snare_hits else 0.0

    # 3. Bass scale conformance (C major: 0, 2, 4, 5, 7, 9, 11)
    c_major_pcs = {0, 2, 4, 5, 7, 9, 11}
    bass_pitches = [e.value for e in bass_events]
    in_key_pitches = sum(1 for p in bass_pitches if (p % 12) in c_major_pcs)
    scale_conformance = in_key_pitches / len(bass_pitches) if bass_pitches else 1.0

    # 4. Note density
    drum_density_per_bar = len(drums_events) / n_bars
    bass_density_per_bar = len(bass_events) / n_bars

    return {
        "n_bars": n_bars,
        "total_drum_events": len(drums_events),
        "total_bass_events": len(bass_events),
        "drum_density_per_bar": round(drum_density_per_bar, 1),
        "bass_density_per_bar": round(bass_density_per_bar, 1),
        "downbeat_kick_bars": f"{downbeat_kicks}/{n_bars}",
        "downbeat_bass_bars": f"{downbeat_bass}/{n_bars}",
        "downbeat_rhythmic_lock": f"{downbeat_locked}/{n_bars} ({downbeat_locked/n_bars:.1%})",
        "shared_kick_bass_attacks": f"{shared_attacks}/{total_kicks} ({shared_attacks/max(total_kicks, 1):.1%})",
        "snare_backbeat_conformance": f"{snare_on_backbeat}/{len(snare_hits)} ({backbeat_rate:.1%})",
        "bass_scale_conformance": f"{in_key_pitches}/{len(bass_pitches)} ({scale_conformance:.1%})",
    }


def generate_matched_chunk(
    model,
    val_ds: ChunkRoleDataset,
    target: dict,
    out_dir: Path,
    device: str = "cpu",
    temperature: float = 0.9,
    top_p: float = 0.9,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    song_id = target["song_id"]
    chunk_idx = target["chunk_idx"]
    n_bars = target["n_bars"]
    name = target["name"]

    # 1. Generate Drums
    d_idx = val_ds.items.index((song_id, chunk_idx, "drums"))
    d_item = val_ds[d_idx]
    d_prompt = d_item["input_ids"][:d_item["target_start"]].to(device)
    d_budget = calculate_generation_budget("drums", n_bars)

    d_processors = LogitsProcessorList([
        GrammarLogitsProcessor(role="drums", planned_bars=n_bars, target_start=len(d_prompt))
    ])

    with torch.no_grad():
        with torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            d_out = model.generate(
                input_ids=d_prompt[None],
                do_sample=True,
                top_p=top_p,
                temperature=temperature,
                max_new_tokens=d_budget,
                eos_token_id=V.EOS,
                pad_token_id=V.PAD,
                logits_processor=d_processors,
                use_cache=True,
            )

    d_tokens = d_out[0, len(d_prompt):].tolist()
    if V.EOS in d_tokens:
        d_tokens = d_tokens[:d_tokens.index(V.EOS)]
    d_events, d_nb = decode_bars("drums", d_tokens)

    # 2. Generate Bass
    b_idx = val_ds.items.index((song_id, chunk_idx, "bass"))
    b_item = val_ds[b_idx]
    b_prompt = b_item["input_ids"][:b_item["target_start"]].to(device)
    b_budget = calculate_generation_budget("bass", n_bars)

    b_processors = LogitsProcessorList([
        GrammarLogitsProcessor(role="bass", planned_bars=n_bars, target_start=len(b_prompt))
    ])

    with torch.no_grad():
        with torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            b_out = model.generate(
                input_ids=b_prompt[None],
                do_sample=True,
                top_p=top_p,
                temperature=temperature,
                max_new_tokens=b_budget,
                eos_token_id=V.EOS,
                pad_token_id=V.PAD,
                logits_processor=b_processors,
                use_cache=True,
            )

    b_tokens = b_out[0, len(b_prompt):].tolist()
    if V.EOS in b_tokens:
        b_tokens = b_tokens[:b_tokens.index(V.EOS)]
    b_events, b_nb = decode_bars("bass", b_tokens)

    # 3. Audio synthesis with known alignment and timing
    d_wav = out_dir / f"{name}_drums.wav"
    b_wav = out_dir / f"{name}_bass.wav"
    mix_wav = out_dir / f"{name}_mix.wav"

    render_events_to_wav("drums", d_events, d_wav, tempo=target["tempo"])
    render_events_to_wav("bass", b_events, b_wav, tempo=target["tempo"])
    render_multitrack_to_wav({"drums": d_events, "bass": b_events}, mix_wav, tempo=target["tempo"])

    # 4. Coherence evaluation
    analysis = evaluate_musical_coherence(d_events, b_events, n_bars)
    analysis["drums_wav"] = str(d_wav)
    analysis["bass_wav"] = str(b_wav)
    analysis["mix_wav"] = str(mix_wav)

    return analysis


def run_matched_evaluation(
    checkpoint_path: Path,
    tokens_dir: Path,
    out_dir: Path,
    device: str = "cpu",
    temperature: float = 0.9,
    top_p: float = 0.9,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Loading checkpoint {checkpoint_path} on {device}...", flush=True)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    step = ckpt.get("step", "unknown")

    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.config.use_cache = True
    model.eval()

    val_ds = ChunkRoleDataset(tokens_dir, "val", max_len=4096, train=False, seed=seed)

    results = {}
    for target in MATCHED_TARGETS:
        print(f"\nGenerating matched pair: {target['name']} ({target['label']}, {target['n_bars']} bars, tempo={target['tempo']})...", flush=True)
        res = generate_matched_chunk(model, val_ds, target, out_dir, device=device, temperature=temperature, top_p=top_p)
        results[target["name"]] = res

        print("Musical Analysis:")
        for k, v in res.items():
            if not k.endswith("_wav"):
                print(f"  - {k:<28}: {v}")

    report_path = out_dir / f"matched_audio_step{step}.json"
    with open(report_path, "w") as f:
        json.dump({"step": step, "results": results}, f, indent=2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("data/runs/drums_bass_v1/best.pt"))
    ap.add_argument("--tokens", type=Path, default=Path("data/tokens"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/eval/matched_audio"))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_matched_evaluation(
        checkpoint_path=args.checkpoint,
        tokens_dir=args.tokens,
        out_dir=args.out_dir,
        device=args.device,
        temperature=args.temp,
        top_p=args.top_p,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
