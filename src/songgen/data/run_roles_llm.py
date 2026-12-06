"""Runner script for LLM role picking (S5).

Supports running on CPU (`--num-gpu 0`), mock mode (`--model mock`),
and full GPU mode after training finishes (`--num-gpu -1` or default).

Usage:
  # Dry run to inspect candidate tables for 5 songs:
  python -m songgen.data.run_roles_llm --limit 5 --dry-run

  # Mock mode on CPU:
  python -m songgen.data.run_roles_llm --limit 10 --model mock

  # Live Ollama on CPU (num_gpu 0 ensures no VRAM is taken while training):
  python -m songgen.data.run_roles_llm --limit 5 --num-gpu 0

  # Full dataset run (after training):
  python -m songgen.data.run_roles_llm --parquet data/parquet --out data/parquet/picks_llm.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .roles_llm import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    MockLLMClient,
    OllamaClient,
    RolePickCache,
    build_role_pick_prompt,
    extract_candidates,
    pick_roles_for_song,
)


def main():
    ap = argparse.ArgumentParser(description="LLM Role Picking Runner (S5)")
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/parquet/picks_llm.parquet"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache/roles"))
    ap.add_argument("--model", type=str, default="llama3.1:latest")
    ap.add_argument("--num-gpu", type=int, default=None,
                    help="Set to 0 to force CPU inference in Ollama (no GPU VRAM allocation).")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of songs processed.")
    ap.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    ap.add_argument("--dry-run", action="store_true", help="Print candidate tables without querying model.")
    ap.add_argument("--force-refresh", action="store_true", help="Bypass cache.")
    args = ap.parse_args()

    tracks_df = pd.read_parquet(args.parquet / "tracks.parquet")
    songs_df = pd.read_parquet(args.parquet / "songs.parquet")

    # Only process kept songs
    kept_songs = set(songs_df.loc[songs_df.status == "kept", "song_id"])
    tracks_df = tracks_df[tracks_df.song_id.isin(kept_songs)]

    unique_songs = tracks_df.song_id.unique().tolist()
    if args.limit:
        unique_songs = unique_songs[:args.limit]

    print(f"Loaded {len(tracks_df)} tracks across {len(unique_songs)} target songs.")

    if args.dry_run:
        print("\n--- DRY RUN: Showing candidate tables for first 3 songs ---")
        for s_id in unique_songs[:3]:
            sub = tracks_df[tracks_df.song_id == s_id]
            d, b, cands = extract_candidates(sub)
            print(f"\n[Song: {s_id}]")
            print(f"  Deterministic drums tracks: {d}")
            print(f"  Deterministic bass tracks:  {b}")
            print(f"  Candidate tracks for rhythm/lead: {len(cands)}")
            prompt = build_role_pick_prompt(s_id, cands)
            print(prompt)
        return

    # Initialize client
    if args.model == "mock":
        # Returns a mock JSON pick
        client = MockLLMClient(
            default_response='{"rhythm": {"track_idx": null, "confidence": 0.0, "reasoning": "Mock abstention"}, '
                             '"lead": {"track_idx": null, "confidence": 0.0, "reasoning": "Mock abstention"}}'
        )
    else:
        client = OllamaClient(
            model=args.model,
            num_gpu=args.num_gpu,
        )

    cache = RolePickCache(args.cache_dir)
    print(f"Using client: {client.model_name} (num_gpu={args.num_gpu})")

    results = []
    by_song = {s_id: g for s_id, g in tracks_df.groupby("song_id", sort=False) if s_id in unique_songs}

    for idx, (song_id, sub_df) in enumerate(by_song.items(), 1):
        picks = pick_roles_for_song(
            song_id=song_id,
            tracks_df=sub_df,
            client=client,
            cache=cache,
            confidence_threshold=args.confidence,
            force_refresh=args.force_refresh,
        )
        for role_name in ("drums", "bass", "rhythm", "lead"):
            results.append({
                "song_id": song_id,
                "role": role_name,
                "track_idx": picks.picks[role_name],
                "confidence": picks.confidences[role_name],
                "family": picks.families[role_name],
                "source": picks.sources[role_name],
                "reasoning": picks.reasonings[role_name],
            })
        if idx % 100 == 0 or idx == len(by_song):
            print(f"Processed {idx}/{len(by_song)} songs...")

    res_df = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_parquet(args.out, index=False)
    print(f"\nWrote role picks to {args.out}")

    # Summary statistics
    active_df = res_df[res_df.track_idx.notna()]
    print("\nAssigned roles count:")
    print(active_df.groupby("role").song_id.nunique().to_string())
    print("\nSource breakdown by role:")
    print(res_df.groupby(["role", "source"]).size().to_string())


if __name__ == "__main__":
    main()
