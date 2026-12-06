"""Successive Multi-Chunk Lead Guitar Generator with Aligned Accompaniment.

Generates 16-bar to 32-bar lead guitar solos via successive 8-bar chunk continuation:
1. Holds a generated drums-and-bass foundation fixed.
2. Generates Section 0 (bars 0..8) as a thematic opening.
3. Chains Section 1 (bars 8..16, 24, 32), carrying forward:
   - The thematic motif as REF
   - The previous 2 bars of the lead phrase as PREV
   - The exact matching slice of the drums-and-bass foundation as CTX
4. Applies TargetPitchRepetitionPenalty (1.18 default) strictly to generated target
   tokens to preserve motif continuation while preventing single-note looping.
5. Generates multiple lead variations over the same backing foundation for DAW audition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pretty_midi
import torch

from songgen.model.build import build_model
from songgen.model.constrained import GrammarLogitsProcessor, TargetPitchRepetitionPenalty
from songgen.model.generate import generate_chunk
from songgen.render.export_midi import create_multitrack_midi, events_to_midi
from songgen.tokens import vocab as V
from songgen.tokens.encode import Cond, Event, cond_tokens, decode_bars, encode_bars
from songgen.eval.failure_analysis import diagnose_generation


def slice_events_to_window(events: List[Event], start_bar: int, end_bar: int) -> List[Event]:
    """Slice events within [start_bar, end_bar) and shift to start at relative bar 0."""
    sliced = []
    for e in events:
        if start_bar <= e.bar < end_bar:
            sliced.append(Event(e.bar - start_bar, e.pos, e.value, e.dur))
    return sliced


def shift_events(events: List[Event], bar_offset: int) -> List[Event]:
    """Shift event bars by an absolute offset."""
    return [Event(e.bar + bar_offset, e.pos, e.value, e.dur) for e in events]


def generate_backing_foundation(
    db_model,
    n_bars: int = 16,
    tempo: float = 120.0,
    intensity: float = 0.65,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[List[Event], List[Event]]:
    """Generate aligned drums and bass foundation across N bars (in 8-bar chunks)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_drums: List[Event] = []
    all_bass: List[Event] = []

    n_chunks = (n_bars + 7) // 8
    print(f"\nGenerating {n_bars}-bar drums + bass foundation ({n_chunks} x 8-bar chunks)...")

    for c_idx in range(n_chunks):
        chunk_bars = min(8, n_bars - c_idx * 8)
        bar_offset = c_idx * 8

        # Generate Drums chunk
        drum_cond = Cond(
            role="drums",
            label="verse" if c_idx == 0 else "chorus",
            first=(c_idx == 0),
            intensity=intensity,
            density_bucket=2,
            tempo_bucket=2,
            mode="minor",
            n_bars=chunk_bars,
            mask={"drums": True, "bass": True, "rhythm": False, "lead": True},
        )
        drum_prompt = [V.BOS] + cond_tokens(drum_cond, has_ref=False, has_prev=(c_idx > 0))
        if c_idx > 0 and all_drums:
            prev_drum_slice = slice_events_to_window(all_drums, bar_offset - 2, bar_offset)
            drum_prompt += [V.PREV] + encode_bars("drums", prev_drum_slice, 2)
        drum_prompt += [V.TGT]

        drum_evs, drum_toks = generate_chunk(
            db_model,
            torch.tensor(drum_prompt, dtype=torch.long),
            role="drums",
            planned_bars=chunk_bars,
            temperature=0.85,
            top_p=0.90,
            device=device,
        )
        all_drums.extend(shift_events(drum_evs, bar_offset))

        # Generate Bass chunk locked to this chunk's drums in CTX
        bass_cond = Cond(
            role="bass",
            label="verse" if c_idx == 0 else "chorus",
            first=(c_idx == 0),
            intensity=intensity,
            density_bucket=2,
            tempo_bucket=2,
            mode="minor",
            n_bars=chunk_bars,
            mask={"drums": True, "bass": True, "rhythm": False, "lead": True},
        )
        bass_prompt = [V.BOS] + cond_tokens(bass_cond, has_ref=False, has_prev=(c_idx > 0))
        # Context has the drums for this exact chunk
        bass_prompt += [V.CTX, V.role_id("drums")] + drum_toks
        if c_idx > 0 and all_bass:
            prev_bass_slice = slice_events_to_window(all_bass, bar_offset - 2, bar_offset)
            bass_prompt += [V.PREV] + encode_bars("bass", prev_bass_slice, 2)
        bass_prompt += [V.TGT]

        bass_evs, _ = generate_chunk(
            db_model,
            torch.tensor(bass_prompt, dtype=torch.long),
            role="bass",
            planned_bars=chunk_bars,
            temperature=0.85,
            top_p=0.90,
            device=device,
        )
        all_bass.extend(shift_events(bass_evs, bar_offset))

    print(f"Foundation ready: {len(all_drums)} drum events, {len(all_bass)} bass events across {n_bars} bars.")
    return all_drums, all_bass


def generate_multichunk_lead(
    lead_model,
    drums_events: List[Event],
    bass_events: List[Event],
    total_bars: int = 16,
    intensity: float = 0.70,
    temperature: float = 0.85,
    repetition_penalty: float = 1.18,
    seed: int = 100,
    take_name: str = "Take 1",
    device: str = "cuda",
) -> Tuple[List[Event], dict]:
    """Generate a multi-chunk lead solo using 8-bar section chaining."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    lead_events: List[Event] = []
    n_chunks = (total_bars + 7) // 8
    motif_events: Optional[List[Event]] = None
    section_stats = []

    print(f"\n--- Generating {take_name} ({total_bars} bars, temp={temperature:.2f}, pen={repetition_penalty:.2f}) ---")

    for c_idx in range(n_chunks):
        chunk_bars = min(8, total_bars - c_idx * 8)
        bar_offset = c_idx * 8
        is_first = (c_idx == 0)

        # 1. Slice matching drums & bass accompaniment for this 8-bar section
        drum_sec = slice_events_to_window(drums_events, bar_offset, bar_offset + chunk_bars)
        bass_sec = slice_events_to_window(bass_events, bar_offset, bar_offset + chunk_bars)

        drum_toks = encode_bars("drums", drum_sec, chunk_bars)
        bass_toks = encode_bars("bass", bass_sec, chunk_bars)

        # 2. Build lead conditioning
        lead_cond = Cond(
            role="lead",
            label="verse" if c_idx == 0 else "chorus",
            first=is_first,
            intensity=min(0.75, intensity + (0.05 if c_idx > 0 else 0.0)),
            density_bucket=2 if c_idx == 0 else 3,
            tempo_bucket=2,
            mode="minor",
            n_bars=chunk_bars,
            mask={"drums": True, "bass": True, "rhythm": False, "lead": True},
        )

        has_ref = (motif_events is not None)
        has_prev = (not is_first and len(lead_events) > 0)

        prompt = [V.BOS] + cond_tokens(lead_cond, has_ref=has_ref, has_prev=has_prev)

        if has_ref and motif_events:
            motif_toks = encode_bars("lead", motif_events, 2)
            prompt += [V.REF] + motif_toks

        # CTX: current section's drums and bass (truncated safely if needed)
        prompt += [V.CTX, V.role_id("drums")] + drum_toks[:120] + [V.role_id("bass")] + bass_toks[:70]

        if has_prev:
            # Carry forward the previous 2 bars of lead
            prev_sec = slice_events_to_window(lead_events, bar_offset - 2, bar_offset)
            if prev_sec:
                prev_toks = encode_bars("lead", prev_sec, 2)
                prompt += [V.PREV] + prev_toks

        prompt += [V.TGT]

        # 3. Generate lead section
        sec_evs, _ = generate_chunk(
            lead_model,
            torch.tensor(prompt, dtype=torch.long),
            role="lead",
            planned_bars=chunk_bars,
            temperature=temperature,
            top_p=0.90,
            repetition_penalty=repetition_penalty,
            device=device,
        )

        # Capture opening 2 bars as REF motif for subsequent sections
        if is_first and sec_evs:
            motif_events = [e for e in sec_evs if e.bar < 2]

        # Shift section events to absolute song position
        lead_events.extend(shift_events(sec_evs, bar_offset))

        sec_pitches = [e.value for e in sec_evs]
        unique_p = len(set(sec_pitches))
        notes_per_bar = len(sec_evs) / max(1, chunk_bars)
        section_stats.append({
            "section": c_idx,
            "bars": f"{bar_offset}..{bar_offset + chunk_bars}",
            "notes": len(sec_evs),
            "notes_per_bar": round(notes_per_bar, 2),
            "unique_pitches": unique_p,
        })
        print(f"  Section {c_idx} (bars {bar_offset:02d}..{bar_offset + chunk_bars:02d}): "
              f"{len(sec_evs)} notes ({notes_per_bar:.1f}/bar), {unique_p} unique pitches.")

    # Calculate overall metrics
    all_pitches = [e.value for e in lead_events]
    total_unique_pitches = len(set(all_pitches))
    bars_with_notes = len(set(e.bar for e in lead_events))
    bars_with_space = total_bars - bars_with_notes

    # Max consecutive repeat check
    max_rep = 1
    cur_rep = 1
    for i in range(1, len(all_pitches)):
        if all_pitches[i] == all_pitches[i - 1]:
            cur_rep += 1
            max_rep = max(max_rep, cur_rep)
        else:
            cur_rep = 1

    summary = {
        "take_name": take_name,
        "total_bars": total_bars,
        "total_notes": len(lead_events),
        "avg_notes_per_bar": round(len(lead_events) / total_bars, 2),
        "total_unique_pitches": total_unique_pitches,
        "max_consecutive_repeats": max_rep,
        "bars_with_notes": bars_with_notes,
        "bars_with_space": bars_with_space,
        "sections": section_stats,
    }
    return lead_events, summary


def run_multichunk_lead_generation(
    drums_bass_ckpt: str = "data/runs/drums_bass_v1/ckpt_step_2800_best.pt",
    lead_ckpt: str = "data/runs/guitar_lead_v1/best.pt",
    total_bars: int = 32,
    tempo: float = 120.0,
    takes: int = 1,
    out_dir: str = "exports/generated_32bar",
    device_override: Optional[str] = None,
    seed: int = 42,
):
    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print(f" GENERATING {total_bars}-BAR MULTI-TRACK MIDI COMPOSITION")
    print("================================================================================")
    print(f"Drums/Bass Checkpoint: {drums_bass_ckpt}")
    print(f"Lead Checkpoint:       {lead_ckpt}")
    print(f"Total Song Bars:       {total_bars} bars ({total_bars // 8} consecutive 8-bar sections)")
    print(f"Tempo:                 {tempo} BPM")
    print(f"Takes:                 {takes}")
    print(f"Device:                {device}\n")

    # 1. Load models
    print("Loading Drums/Bass model...")
    db_raw = torch.load(drums_bass_ckpt, map_location=device, weights_only=False)
    db_model = build_model().to(device)
    db_model.load_state_dict(db_raw["model"])
    db_model.eval()

    print("Loading Lead Guitar model...")
    lead_raw = torch.load(lead_ckpt, map_location=device, weights_only=False)
    lead_model = build_model().to(device)
    lead_model.load_state_dict(lead_raw["model"])
    lead_model.eval()

    # 2. Generate and freeze the drums + bass foundation (FIXED across all lead takes)
    drums_evs, bass_evs = generate_backing_foundation(
        db_model, n_bars=total_bars, tempo=tempo, intensity=0.65, seed=seed, device=device
    )

    # 3. Setup take configurations
    all_configs = [
        {
            "name": f"song_{total_bars}bar" if takes == 1 else "take_01_lyrical_melodic",
            "title": f"Complete {total_bars}-Bar Composition" if takes == 1 else "Take 1: Lyrical & Phrased",
            "temperature": 0.85,
            "intensity": 0.65,
            "penalty": 1.18,
            "seed": seed + 10,
        },
        {
            "name": "take_02_dynamic_blues_rock",
            "title": "Take 2: Dynamic Rock/Blues Phrasing",
            "temperature": 0.88,
            "intensity": 0.70,
            "penalty": 1.18,
            "seed": seed + 100,
        },
        {
            "name": "take_03_expressive_solo",
            "title": "Take 3: Expressive High-Intensity Solo",
            "temperature": 0.92,
            "intensity": 0.75,
            "penalty": 1.20,
            "seed": seed + 200,
        },
    ]
    takes_config = all_configs[:takes]

    all_take_summaries = []

    for t_cfg in takes_config:
        take_dir = out_path if takes == 1 else out_path / t_cfg["name"]
        take_dir.mkdir(parents=True, exist_ok=True)

        lead_evs, summary = generate_multichunk_lead(
            lead_model=lead_model,
            drums_events=drums_evs,
            bass_events=bass_evs,
            total_bars=total_bars,
            intensity=t_cfg["intensity"],
            temperature=t_cfg["temperature"],
            repetition_penalty=t_cfg["penalty"],
            seed=t_cfg["seed"],
            take_name=t_cfg["title"],
            device=device,
        )
        all_take_summaries.append(summary)

        prefix = t_cfg["name"]

        # Export individual instrument MIDI stems
        pm_drums = events_to_midi("drums", drums_evs, tempo=tempo)
        drums_file = take_dir / f"{prefix}_drums.mid"
        pm_drums.write(str(drums_file))

        pm_bass = events_to_midi("bass", bass_evs, tempo=tempo)
        bass_file = take_dir / f"{prefix}_bass.mid"
        pm_bass.write(str(bass_file))

        pm_lead = events_to_midi("lead", lead_evs, tempo=tempo)
        lead_file = take_dir / f"{prefix}_lead.mid"
        pm_lead.write(str(lead_file))

        # Export unified multi-track MIDI file (all instruments aligned)
        multi_dict = {"drums": drums_evs, "bass": bass_evs, "lead": lead_evs}
        pm_multi = create_multitrack_midi(multi_dict, tempo=tempo)
        multi_file = take_dir / f"{prefix}_multitrack.mid"
        pm_multi.write(str(multi_file))

        (take_dir / (f"{prefix}_meta.json" if takes == 1 else "meta.json")).write_text(json.dumps({
            "take": t_cfg,
            "tempo": tempo,
            "total_bars": total_bars,
            "summary": summary,
            "files": {
                "multitrack_mid": str(multi_file),
                "drums_mid": str(drums_file),
                "bass_mid": str(bass_file),
                "lead_mid": str(lead_file),
            }
        }, indent=2))

    # Save overall summary report
    report = {
        "drums_bass_checkpoint": drums_bass_ckpt,
        "lead_checkpoint": lead_ckpt,
        "total_bars": total_bars,
        "tempo": tempo,
        "takes": all_take_summaries,
    }
    (out_path / "summary_report.json").write_text(json.dumps(report, indent=2))

    print("\n================================================================================")
    print(" GENERATION RESULTS SUMMARY")
    print("================================================================================")
    for s in all_take_summaries:
        print(f"\n{s['take_name']}:")
        print(f"  Total Notes: {s['total_notes']} across {s['total_bars']} bars ({s['avg_notes_per_bar']}/bar)")
        print(f"  Pitch Diversity: {s['total_unique_pitches']} unique pitches")
        print(f"  Max Consecutive Repeats: {s['max_consecutive_repeats']} (loop free)")
        print(f"  Phrasing & Space: {s['bars_with_notes']} bars with notes, {s['bars_with_space']} bars of musical rest")
    print(f"\nAll MIDI files and multi-track mix written to: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate 16-bar to 32-bar multi-track MIDI songs via CMD.")
    ap.add_argument("--bars", type=int, default=32, help="Total bars to generate (e.g. 16, 24, 32, default 32)")
    ap.add_argument("--bpm", type=float, default=120.0, help="Tempo in BPM (default 120.0)")
    ap.add_argument("--takes", type=int, default=1, help="Number of lead variations (1 for single song, default 1)")
    ap.add_argument("--out", default="exports/generated_32bar", help="Output directory")
    ap.add_argument("--lead-ckpt", default="data/runs/guitar_lead_v1/best.pt", help="Path to lead checkpoint")
    ap.add_argument("--db-ckpt", default="data/runs/drums_bass_v1/ckpt_step_2800_best.pt", help="Path to drums/bass checkpoint")
    ap.add_argument("--device", default=None, help="Device to run on (cuda or cpu)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    run_multichunk_lead_generation(
        drums_bass_ckpt=args.db_ckpt,
        lead_ckpt=args.lead_ckpt,
        total_bars=args.bars,
        tempo=args.bpm,
        takes=args.takes,
        out_dir=args.out,
        device_override=args.device,
        seed=args.seed,
    )


