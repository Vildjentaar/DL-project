"""Generate blinded pairs with identical MIDI lead and conditioned/unconditioned accompaniment."""

import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch

from ..model.build import build_model
from ..model.generate import generate_chunk
from ..tokens import vocab as V
from ..tokens.encode import Event
from .pilot_data import TARGET_ROLES
from .pilot_train import example
from .prototype import BARS, write_midi


def choose_leads(rows, count, seed):
    by_track = defaultdict(list)
    for row in rows:
        if row["split"] != "test":
            raise ValueError("Listening pairs must use the held-out test inputs.")
        bars = defaultdict(list)
        for raw in row["roles"]["lead"]:
            event = Event(*raw)
            bars[event.bar].append(event)
        for source_bar, notes in bars.items():
            if not 4 <= len(notes) <= 8 or len({note.value for note in notes}) < 3:
                continue
            first = notes[0].pos
            phrase = []
            for index, note in enumerate(notes):
                end = notes[index + 1].pos if index + 1 < len(notes) else V.N_POS
                phrase.append(Event(0, note.pos - first, V.fold_pitch("lead", note.value),
                                    min(note.dur, end - note.pos)))
            if all(note.dur > 0 for note in phrase):
                by_track[row["track_id"]].append((row, source_bar, phrase))

    def order(value):
        return sha256(f"{seed}:{value}".encode()).digest()

    candidates = [min(items, key=lambda item: order((track, item[0]["start_bar"], item[1])))
                  for track, items in sorted(by_track.items(), key=lambda pair: order(pair[0]))]
    diverse, rest = [], []
    artists = set()
    for item in candidates:
        artist = item[0]["artist"]
        (rest if artist in artists else diverse).append(item)
        artists.add(artist)
    chosen = (diverse + rest)[:count]
    if len(chosen) != count:
        raise ValueError(f"Only {len(chosen)} usable held-out sources for {count} pairs")
    return chosen


def sample_roles(model, lead, conditioned, seed, device):
    roles = {"lead": lead}
    for index, role in enumerate(TARGET_ROLES):
        torch.manual_seed(seed + index)
        prompt = example(role, [], lead if conditioned else [])
        events, tokens = generate_chunk(model, torch.tensor(prompt.tokens[:prompt.target_start]),
                                        role, BARS, temperature=0.8, top_p=0.9, device=device)
        if tokens.count(V.BAR) != BARS or not events:
            raise ValueError(f"Invalid or empty {role} part")
        roles[role] = events
    return roles


def run(data, checkpoint, out, count, seed, device):
    rows = json.loads(data.read_bytes())
    cases = choose_leads(rows, count, seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(**state["model_options"]).to(device)
    model.load_state_dict(state["model"])
    placements = [True] * (count // 2) + [False] * (count - count // 2)
    Random(seed).shuffle(placements)
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    key = []
    for index, ((row, source_bar, phrase), a_conditioned) in enumerate(zip(cases, placements), 1):
        lead = [note._replace(bar=bar) for bar in (0, 4) for note in phrase]
        for attempt in range(4):
            sampling_seed = seed + index * 100 + attempt * 10
            try:
                variants = [sample_roles(model, lead, condition, sampling_seed, device)
                            for condition in (a_conditioned, not a_conditioned)]
                break
            except ValueError:
                if attempt == 3:
                    raise
        pair = f"{index:02}"
        for letter, roles in zip("AB", variants):
            write_midi(clips / f"{pair}-{letter}.mid", roles, 120)
        key.append({"pair": pair, "conditioned": "A" if a_conditioned else "B",
                    "source": row["track_id"], "artist": row["artist"],
                    "source_bar_one_based": row["start_bar"] + source_bar + 1, "sampling_seed": sampling_seed})
        print(f"Exported pair {pair}/{count:02}", flush=True)
    with (out / "key.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    run(args.data, args.checkpoint, args.out, args.count, args.seed, args.device)


if __name__ == "__main__":
    main()
