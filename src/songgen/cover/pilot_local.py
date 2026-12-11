"""Fine-tune accompaniment generation with motif context aligned to the target bar."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from ..model.build import build_model
from ..model.generate import generate_chunk
from ..tokens import vocab as V
from ..tokens.encode import Cond, Event, assemble_example, encode_bars
from .pilot_data import TARGET_ROLES
from .pilot_train import measure, train
from .prototype import BARS, load_motif, paired_placements, write_midi


def one_bar(notes):
    return [note._replace(bar=0, dur=min(note.dur, V.N_POS - note.pos)) for note in notes]


def example(role, bar, notes, lead, previous):
    cond = Cond(role, "verse", bar == 0, 0.5, 2, 2, "minor", 1, dict.fromkeys(V.ROLES, True))
    ctx = {"lead": encode_bars("lead", lead, 1)} if lead else {}
    prev = encode_bars(role, one_bar(previous), 1) if previous else None
    return assemble_example(cond, encode_bars(role, one_bar(notes), 1), ctx=ctx, prev=prev)


def examples(windows):
    train_rows, anchor_rows, other_rows = [], [], []
    for window in windows:
        by_role = {}
        for role, events in window["roles"].items():
            bars = defaultdict(list)
            for raw in events:
                event = Event(*raw)
                bars[event.bar].append(event)
            by_role[role] = bars
        for bar in range(BARS):
            lead = one_bar(by_role["lead"][bar])
            # Preserve timing and note count in the pitch intervention.
            shifted = [event._replace(value=event.value + (5 if max(n.value for n in lead) <= 90 else -5))
                       for event in lead]
            for role in TARGET_ROLES:
                notes = by_role[role][bar]
                previous = by_role[role][bar - 1]
                aligned = example(role, bar, notes, lead, previous)
                wrong = example(role, bar, notes, shifted, previous)
                absent = example(role, bar, notes, [], previous)
                row = aligned, wrong, absent
                if window["split"] == "train":
                    train_rows.append(row)
                elif lead:
                    anchor_rows.append(row)
                else:
                    other_rows.append(row)
    return train_rows, anchor_rows, other_rows


def evaluate(model, anchor_rows, other_rows, batch, device):
    anchor = measure(model, anchor_rows, batch, device)
    other = measure(model, other_rows, batch, device)
    return {"aligned": anchor["aligned"], "pitch_shifted": anchor["shifted_one_bar"],
            "absent": anchor["absent"], "bars_without_motif": other["aligned"]}


def render(model, motif, out, seed, device):
    result = {}
    for name, placement in paired_placements(seed).items():
        tracks = {role: [] for role in TARGET_ROLES}
        tracks["lead"] = [note._replace(bar=bar) for bar in placement for note in motif]
        for index, role in enumerate(TARGET_ROLES):
            previous = []
            for bar in range(BARS):
                torch.manual_seed(seed + index * BARS + bar)
                prompt = example(role, bar, [], motif if bar in placement else [], previous)
                generated, tokens = generate_chunk(model, torch.tensor(prompt.tokens[:prompt.target_start]),
                                                   role, 1, temperature=0.8, top_p=0.9, device=device)
                if tokens.count(V.BAR) != 1:
                    raise RuntimeError(f"{role} did not generate exactly one bar")
                previous = generated
                tracks[role].extend(note._replace(bar=bar) for note in generated)
            if not tracks[role]:
                raise RuntimeError(f"{role} has no notes across eight bars")
        write_midi(out / f"{name}.mid", tracks, 120)
        result[name] = {"motif_bars": [bar + 1 for bar in placement],
                        "notes_by_role": {role: len(notes) for role, notes in tracks.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("motif", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    motif = load_motif(args.motif)
    if any(not V.ROLE_RANGE["lead"][0] <= n.value <= V.ROLE_RANGE["lead"][1] for n in motif):
        parser.error("The motif must fit the lead pitch range")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(**checkpoint["model_options"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    train_rows, anchors, others = examples(json.loads(args.data.read_bytes()))
    print(f"{len(train_rows)} training examples, {len(anchors)} motif and {len(others)} other validation examples", flush=True)
    before = evaluate(model, anchors, others, 8, args.device)
    history = train(model, train_rows, args.steps, 8, args.seed, args.device, 0)
    after = evaluate(model, anchors, others, 8, args.device)
    path = args.out / "local_report.json"
    report = {"seed": args.seed, "steps": args.steps, "train_examples": len(train_rows),
              "anchored_val_examples": len(anchors), "other_val_examples": len(others),
              "validation_nll_before": before, "validation_nll_after": after, "training_loss": history}
    torch.save({"model": model.state_dict(), "model_options": checkpoint["model_options"],
                "conditioning": "bar_local"}, args.out / "local_checkpoint.pt")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation after fine-tuning: {after}", flush=True)
    report["conditions"] = render(model, motif, args.out, args.seed, args.device)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Exported both MIDI arrangements to {args.out}", flush=True)


if __name__ == "__main__":
    main()
