"""Generate coherent multi-instrument MIDI snippets (Drums + Bass) from a trained checkpoint.

Workflow:
1. Generates Drums from a condition prompt (tempo, intensity, label, bar count).
2. Generates Bass conditioned on the generated Drums via the CTX context block.
3. Decodes and validates both tracks using grammar constraints.
4. Exports separate standard .mid files (_drums.mid, _bass.mid, and _multitrack.mid)
   ready for immediate VST testing in any DAW.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from songgen.model.build import build_model
from songgen.model.generate import generate_chunk
from songgen.render.export_midi import export_multitrack_tokens
from songgen.tokens import vocab as V
from songgen.tokens.encode import Cond, cond_tokens

STYLES = [
    {
        "name": "01_driving_rock_chorus_8bar",
        "label": "chorus",
        "n_bars": 8,
        "tempo_bpm": 132.0,
        "tempo_bucket": 3,
        "intensity": 0.85,
        "density_bucket": 3,
        "mode": "minor",
    },
    {
        "name": "02_groove_verse_8bar",
        "label": "verse",
        "n_bars": 8,
        "tempo_bpm": 115.0,
        "tempo_bucket": 2,
        "intensity": 0.55,
        "density_bucket": 2,
        "mode": "minor",
    },
    {
        "name": "03_heavy_bridge_4bar",
        "label": "bridge",
        "n_bars": 4,
        "tempo_bpm": 140.0,
        "tempo_bucket": 3,
        "intensity": 0.90,
        "density_bucket": 4,
        "mode": "minor",
    },
    {
        "name": "04_tight_intro_4bar",
        "label": "intro",
        "n_bars": 4,
        "tempo_bpm": 105.0,
        "tempo_bucket": 2,
        "intensity": 0.40,
        "density_bucket": 1,
        "mode": "major",
    },
]


def load_model_from_checkpoint(checkpoint_path: Path, device: str = "cpu"):
    print(f"Loading checkpoint: {checkpoint_path} on {device}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    step = ckpt.get("step", "unknown")
    val_loss = ckpt.get("val_loss", None)
    print(f"  Checkpoint step: {step}, prior val loss: {val_loss:.6f}" if val_loss else f"  Step: {step}")

    model = build_model().to(device)
    model.load_state_dict(ckpt["model"])
    model.config.use_cache = True
    model.eval()
    return model, step, val_loss


def generate_drums_and_bass(
    model,
    style: dict,
    device: str = "cpu",
    temperature: float = 0.85,
    top_p: float = 0.90,
    seed: int = 42,
) -> Dict[str, List[int]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    label = style["label"]
    n_bars = style["n_bars"]
    intensity = style["intensity"]
    density = style["density_bucket"]
    tempo_b = style["tempo_bucket"]
    mode = style["mode"]

    active_mask = {"drums": True, "bass": True, "rhythm": False, "lead": False}

    # 1. Generate DRUMS
    cond_d = Cond(
        role="drums",
        label=label,
        first=True,
        intensity=intensity,
        density_bucket=density,
        tempo_bucket=tempo_b,
        mode=mode,
        n_bars=n_bars,
        mask=active_mask,
    )
    prompt_d_tokens = [V.BOS] + cond_tokens(cond_d, has_ref=False, has_prev=False) + [V.TGT]
    prompt_d = torch.tensor([prompt_d_tokens], dtype=torch.long)

    t0 = time.time()
    events_d, gen_tokens_d = generate_chunk(
        model=model,
        prompt_ids=prompt_d,
        role="drums",
        planned_bars=n_bars,
        temperature=temperature,
        top_p=top_p,
        use_constraints=True,
        device=device,
    )
    t_drums = time.time() - t0

    # 2. Generate BASS (conditioned on generated drums in CTX)
    cond_b = Cond(
        role="bass",
        label=label,
        first=True,
        intensity=intensity,
        density_bucket=density,
        tempo_bucket=tempo_b,
        mode=mode,
        n_bars=n_bars,
        mask=active_mask,
    )
    # CTX block layout: CTX ROLE_drums <tokens_of_drums>
    prompt_b_tokens = (
        [V.BOS]
        + cond_tokens(cond_b, has_ref=False, has_prev=False)
        + [V.CTX, V.role_id("drums")]
        + gen_tokens_d
        + [V.TGT]
    )
    prompt_b = torch.tensor([prompt_b_tokens], dtype=torch.long)

    t1 = time.time()
    events_b, gen_tokens_b = generate_chunk(
        model=model,
        prompt_ids=prompt_b,
        role="bass",
        planned_bars=n_bars,
        temperature=temperature,
        top_p=top_p,
        use_constraints=True,
        device=device,
    )
    t_bass = time.time() - t1

    print(f"  -> Generated {len(events_d)} drum events in {t_drums:.2f}s, {len(events_b)} bass events in {t_bass:.2f}s")
    return {
        "drums": gen_tokens_d,
        "bass": gen_tokens_b,
    }


def generate_lead(
    lead_model,
    style: dict,
    drum_tokens: list[int],
    bass_tokens: list[int],
    device: str = "cuda",
    temperature: float = 0.85,
    top_p: float = 0.90,
    seed: int = 42,
) -> list[int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    label = style["label"]
    n_bars = style["n_bars"]
    intensity = style["intensity"]
    density = style["density_bucket"]
    tempo_b = style["tempo_bucket"]
    mode = style["mode"]

    active_mask = {"drums": True, "bass": True, "rhythm": False, "lead": True}

    cond_l = Cond(
        role="lead",
        label=label,
        first=True,
        intensity=intensity,
        density_bucket=density,
        tempo_bucket=tempo_b,
        mode=mode,
        n_bars=n_bars,
        mask=active_mask,
    )

    prompt_l_tokens = (
        [V.BOS]
        + cond_tokens(cond_l, has_ref=False, has_prev=False)
        + [V.CTX, V.role_id("drums")]
        + drum_tokens
        + [V.role_id("bass")]
        + bass_tokens
        + [V.TGT]
    )
    prompt_l = torch.tensor([prompt_l_tokens], dtype=torch.long)

    t0 = time.time()
    events_l, gen_tokens_l = generate_chunk(
        model=lead_model,
        prompt_ids=prompt_l,
        role="lead",
        planned_bars=n_bars,
        temperature=temperature,
        top_p=top_p,
        use_constraints=True,
        device=device,
    )
    t_lead = time.time() - t0
    print(f"  -> Generated {len(events_l)} lead guitar events in {t_lead:.2f}s")
    return gen_tokens_l


def main():
    ap = argparse.ArgumentParser(description="Generate model-generated multi-instrument MIDI snippets.")
    ap.add_argument("--checkpoint", type=Path, default=Path("data/runs/drums_bass_v1/ckpt_step_2800_best.pt"))
    ap.add_argument("--lead-checkpoint", type=Path, default=None,
                    help="Optional path to trained lead guitar checkpoint (e.g. data/runs/guitar_lead_v1/best.pt)")
    ap.add_argument("--out", type=Path, default=Path("exports/generated_step2800"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    model, step, val_loss = load_model_from_checkpoint(args.checkpoint, device=args.device)

    lead_model, lead_step, lead_val_loss = None, None, None
    if args.lead_checkpoint:
        lead_model, lead_step, lead_val_loss = load_model_from_checkpoint(args.lead_checkpoint, device=args.device)

    print(f"\nGenerating {len(STYLES)} style snippets from checkpoint step {step}...")
    for idx, style in enumerate(STYLES, 1):
        name = style["name"]
        print(f"\n[{idx}/{len(STYLES)}] Generating '{name}' ({style['label']}, {style['n_bars']} bars, {style['tempo_bpm']} BPM)...")
        seed = args.seed + idx * 7

        tokens_dict = generate_drums_and_bass(
            model=model,
            style=style,
            device=args.device,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=seed,
        )

        if lead_model is not None:
            lead_tokens = generate_lead(
                lead_model=lead_model,
                style=style,
                drum_tokens=tokens_dict["drums"],
                bass_tokens=tokens_dict["bass"],
                device=args.device,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed + 1,
            )
            tokens_dict["lead"] = lead_tokens

        snippet_dir = args.out / name
        written = export_multitrack_tokens(
            role_tokens=tokens_dict,
            out_dir=snippet_dir,
            prefix=name,
            tempo=style["tempo_bpm"],
            export_combined=True,
        )

        meta = {
            "checkpoint": str(args.checkpoint),
            "checkpoint_step": step,
            "checkpoint_val_loss": val_loss,
            "lead_checkpoint": str(args.lead_checkpoint) if args.lead_checkpoint else None,
            "lead_step": lead_step,
            "lead_val_loss": lead_val_loss,
            "style_name": name,
            "label": style["label"],
            "n_bars": style["n_bars"],
            "tempo_bpm": style["tempo_bpm"],
            "intensity": style["intensity"],
            "density_bucket": style["density_bucket"],
            "mode": style["mode"],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": seed,
            "token_counts": {k: len(v) for k, v in tokens_dict.items()},
            "files": {k: str(v.name) for k, v in written.items()},
        }
        (snippet_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"  Files written to {snippet_dir}:")
        for k, p in written.items():
            print(f"    [{k:>10}] -> {p.name}")

    print(f"\nAll generated snippets exported successfully to: {args.out}")


if __name__ == "__main__":
    main()
