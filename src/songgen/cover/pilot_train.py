"""Train and evaluate a small Transformer with sparse lead context."""

import argparse
from itertools import islice
import json
from pathlib import Path
from random import Random

import torch
import torch.nn.functional as F

from ..model.build import build_model, count_params
from ..model.generate import generate_chunk
from ..tokens import vocab as V
from ..tokens.encode import Cond, Event, assemble_example, encode_bars
from .pilot_data import TARGET_ROLES
from .prototype import BARS, load_motif, paired_placements, write_midi


MODEL_OPTIONS = {"hidden": 128, "layers": 3, "heads": 4, "ffn": 256, "max_position": 2048, "dropout": 0.05}


def example(role, target, lead):
    cond = Cond(role, "verse", True, 0.5, 2, 2, "minor", BARS, dict.fromkeys(V.ROLES, True))
    ctx = {"lead": encode_bars("lead", lead, BARS)} if lead else {}
    item = assemble_example(cond, target, ctx=ctx, max_len=MODEL_OPTIONS["max_position"])
    if item is None or (ctx and "lead" not in item.ctx_roles):
        return None
    return item


def sample_sets(windows, shift=1):
    result = {"train": [], "val": []}
    for window in windows:
        roles = {role: [Event(*event) for event in notes] for role, notes in window["roles"].items()}
        lead = roles["lead"]
        moved = [note._replace(bar=(note.bar + shift) % BARS) for note in lead]
        for role in TARGET_ROLES:
            target = encode_bars(role, roles[role], BARS)
            item = example(role, target, lead)
            shifted = example(role, target, moved)
            absent = example(role, target, [])
            if item is not None and shifted is not None and absent is not None:
                result[window["split"]].append((item, shifted, absent))
    return result


def target_loss(model, items, device):
    length = max(len(item.tokens) for item in items)
    ids = torch.full((len(items), length), V.PAD, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    for index, item in enumerate(items):
        ids[index, :len(item.tokens)] = torch.tensor(item.tokens)
        labels[index, item.target_start:len(item.tokens)] = ids[index, item.target_start:len(item.tokens)]
    ids, labels = ids.to(device), labels[:, 1:].to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(input_ids=ids).logits[:, :-1]
        losses = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    return losses.sum(dim=1), (labels != -100).sum(dim=1)


@torch.inference_mode()
def measure(model, rows, batch, device, shift=1):
    model.eval()
    means = {}
    for column, name in enumerate(("aligned", f"shifted_{shift}_bars" if shift != 1 else "shifted_one_bar", "absent")):
        loss, count = 0.0, 0
        for start in range(0, len(rows), batch):
            value, size = target_loss(model, [row[column] for row in rows[start:start + batch]], device)
            loss += value.sum().item()
            count += size.sum().item()
        means[name] = loss / count
    return means


def train(model, rows, steps, batch, seed, device, ranking_weight):
    rng = Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    indices = list(range(len(rows)))

    def batches():
        while True:
            rng.shuffle(indices)
            for start in range(0, len(indices), batch):
                yield [(rows[i], rng.random() < 0.1) for i in indices[start:start + batch]]

    model.train()
    progress = {}
    for step, items in enumerate(islice(batches(), steps), 1):
        optimizer.zero_grad(set_to_none=True)
        positive = [row[2 if drop else 0] for row, drop in items]
        total, count = target_loss(model, positive, device)
        loss = total.sum() / count.sum()
        # Keep the target and note content fixed. Demand better prediction when the notes are aligned.
        aligned = [idx for idx, (_, drop) in enumerate(items) if not drop]
        if ranking_weight and aligned:
            shifted = [items[idx][0][1] for idx in aligned]
            negative, neg_count = target_loss(model, shifted, device)
            gap = negative / neg_count - total[aligned] / count[aligned]
            loss = loss + ranking_weight * F.relu(0.08 - gap).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            progress[step] = loss.item()
            print(f"step {step}/{steps}: loss {loss.item():.3f}", flush=True)
    return progress


def export_pair(model, motif_path, out, seed, device):
    motif = load_motif(motif_path)
    if any(not V.ROLE_RANGE["lead"][0] <= event.value <= V.ROLE_RANGE["lead"][1] for event in motif):
        raise ValueError("Motif pitches must be in the Transformer lead range (MIDI 40–95).")
    report, by_condition = {}, {}
    for name, placement in paired_placements(seed).items():
        lead = [note._replace(bar=bar) for bar in placement for note in motif]
        tracks = {"lead": lead}
        for index, role in enumerate(TARGET_ROLES):
            torch.manual_seed(seed + index)
            prompt = example(role, [], lead)
            events, tokens = generate_chunk(
                model, torch.tensor(prompt.tokens[:prompt.target_start]), role, BARS,
                temperature=0.8, top_p=0.9, device=device,
            )
            if tokens.count(V.BAR) != BARS or not events:
                raise RuntimeError(f"{name}: no complete nonempty {role} part")
            tracks[role] = events
        filename = f"{name}.mid"
        write_midi(out / filename, tracks, 120)
        by_condition[name] = {role: set(tracks[role]) for role in TARGET_ROLES}
        report[name] = {"midi": filename, "motif_bars": [bar + 1 for bar in placement],
                        "notes_by_role_before_export": {role: len(events) for role, events in tracks.items()}}
    first, second = by_condition.values()
    diagnostics = {
        role: {"identical": first[role] == second[role],
               "event_jaccard": len(first[role] & second[role]) / len(first[role] | second[role])}
        for role in TARGET_ROLES
    }
    return report, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("motif", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1 or args.ranking_weight < 0:
        parser.error("--steps and --batch must be positive and --ranking-weight must be nonnegative")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.data.read_bytes())
    sets = sample_sets(rows)
    if not sets["train"] or not sets["val"]:
        parser.error("Both splits need valid examples.")
    model = build_model(**MODEL_OPTIONS).to(args.device)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if state["model_options"] != MODEL_OPTIONS:
            parser.error("The initial checkpoint architecture differs from the pilot architecture.")
        model.load_state_dict(state["model"])
    print(f"examples: {len(sets['train'])} train, {len(sets['val'])} validation", flush=True)
    baseline = measure(model, sets["val"], args.batch, args.device)
    progress = train(model, sets["train"], args.steps, args.batch, args.seed, args.device, args.ranking_weight)
    metrics = measure(model, sets["val"], args.batch, args.device)
    torch.save({"model": model.state_dict(), "model_options": MODEL_OPTIONS}, args.out / "pilot_checkpoint.pt")
    result = {"seed": args.seed, "device": args.device, "parameters": count_params(model),
              "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
              "ranking_weight": args.ranking_weight,
              "optimizer_steps": args.steps, "examples": {split: len(items) for split, items in sets.items()},
              "msd_track_counts": {split: len({row["track_id"] for row in rows if row["split"] == split}) for split in sets},
              "validation_nll_before": baseline, "validation_nll_after": metrics, "training_loss": progress}
    report_path = args.out / "training_report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["conditions"], result["paired_accompaniment"] = export_pair(model, args.motif, args.out, args.seed, args.device)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report and MIDI pair to {args.out}", flush=True)


if __name__ == "__main__":
    main()
