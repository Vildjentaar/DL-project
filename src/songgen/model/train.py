"""Training loop (S8).

AdamW (0.9/0.95, wd 0.1 on matrices only), warmup + cosine decay, bf16 autocast,
SDPA attention, ~98k tokens per optimizer step via gradient accumulation, loss
normalised per target token across each accumulation group. Early stopping on
validation loss; best and last checkpoints; TensorBoard with per-role/per-label
loss and decoded piano-roll samples.

Usage: python -m songgen.model.train --name drums_bass_v1 [--max-steps N]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..tokens import vocab as V
from ..tokens.dataset import ChunkRoleDataset, TokenBudgetSampler, collate
from ..tokens.encode import decode_bars
from .build import build_model, count_params, padded_vocab


def run_meta(args) -> dict:
    def git(*a):
        try:
            return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    import transformers

    return {"args": {k: str(v) for k, v in vars(args).items()}, "git_commit": git("rev-parse", "HEAD"),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "vocab_size": V.VOCAB_SIZE, "padded_vocab": padded_vocab()}


def make_optimizer(model, lr, wd):
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def lr_at(step, total, peak, warmup, min_ratio):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def batch_loss(model, batch, device):
    """Returns (summed CE over target tokens, per-sample CE sums, per-sample token counts)."""
    ids = batch["input_ids"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        logits = model(input_ids=ids).logits  # right padding + causal: no mask needed
    logits = logits[:, :-1].float()
    tgt = labels[:, 1:]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                         ignore_index=-100, reduction="none").view(tgt.shape)
    per_sample = ce.sum(1)
    ntok = (tgt != -100).sum(1)
    return per_sample.sum(), per_sample.detach(), ntok


@torch.no_grad()
def evaluate(model, ds, batches, device):
    model.eval()
    tot, n = 0.0, 0
    by_role = defaultdict(lambda: [0.0, 0])
    for idxs in batches:
        batch = collate([ds[i] for i in idxs])
        _, per, ntok = batch_loss(model, batch, device)
        for r, l, k in zip(batch["roles"], per.tolist(), ntok.tolist()):
            by_role[r][0] += l
            by_role[r][1] += k
            tot += l
            n += k
    model.train()
    return tot / max(n, 1), {r: s / max(k, 1) for r, (s, k) in by_role.items()}


@torch.no_grad()
def sample_check(model, ds, indices, device, tb, step, max_new=700):
    """Unconstrained sampling from fixed val prompts: valid-decode rate + piano roll."""
    from ..eval.viz import render_pair

    model.eval()
    ok, shown = 0, False
    for i in indices:
        item = ds[i]
        ts = item["target_start"]
        ids = item["input_ids"]
        prompt, truth = ids[:ts], ids[ts:-1].tolist()
        role = item["role"]
        len_tok = next(t for t in prompt.tolist() if V.in_group(t, "len"))
        n_bars = len_tok - V.GROUPS["len"][0] + 1
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model.generate(
                input_ids=prompt[None].to(device), do_sample=True, top_p=0.9, temperature=0.9,
                max_new_tokens=max_new, eos_token_id=V.EOS, pad_token_id=V.PAD, use_cache=True)
        gen = out[0, len(prompt):].tolist()
        gen = gen[: gen.index(V.EOS)] if V.EOS in gen else None  # no EOS = failed
        sample = None
        if gen is not None:
            try:
                evs, nb = decode_bars(role, gen)
                if nb == n_bars:
                    sample, ok = evs, ok + 1
            except ValueError:
                pass
        if not shown:
            true_evs, _ = decode_bars(role, truth)
            img = render_pair(role, true_evs, sample, n_bars, f"{role} / {item['label']}")
            tb.add_image("sample/pianoroll", img, step, dataformats="HWC")
            shown = True
    tb.add_scalar("sample/valid_rate", ok / len(indices), step)
    model.train()
    return ok / len(indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--init-from", type=str, default=None,
                    help="Path to checkpoint .pt to initialize model weights from")
    ap.add_argument("--target-roles", nargs="+", default=None,
                    help="Subset of roles to train on (e.g. drums bass or rhythm)")
    pre, _ = ap.parse_known_args()
    cfg = yaml.safe_load(pre.config.read_text()) if pre.config.exists() else {}
    for k, v in cfg.items():
        if f"--{k.replace('_', '-')}" not in ap._option_string_actions:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v) if not isinstance(v, str) else str,
                            default=v, dest=k)
    ap.set_defaults(**cfg)
    args = ap.parse_args()
    args.tokens, args.runs_dir = Path(args.tokens), Path(args.runs_dir)

    import sys

    # tensorflow's gfile fails on non-ASCII paths (this project lives in "stätrock");
    # a None entry makes tensorboard fall back to its pure-Python file writer.
    sys.modules["tensorflow"] = None
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    run_dir = args.runs_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(run_meta(args), indent=2))
    tb = SummaryWriter(str(run_dir / "tb"))

    train_ds = ChunkRoleDataset(args.tokens, "train", args.max_len, train=True,
                                ref_dropout=args.ref_dropout, ctx_dropout=args.ctx_dropout, seed=args.seed,
                                target_roles=args.target_roles)
    val_ds = ChunkRoleDataset(args.tokens, "val", args.max_len, train=False, seed=args.seed,
                              target_roles=args.target_roles)
    print(f"train items {len(train_ds)}, val items {len(val_ds)}")
    train_sampler = TokenBudgetSampler(train_ds.full_lengths(args.tokens), args.micro_tokens, seed=args.seed)
    stride = max(1, len(val_ds) // args.eval_items)
    val_idx = np.arange(0, len(val_ds), stride)
    val_lengths = val_ds.full_lengths(args.tokens)[val_idx]
    val_batches = [[int(val_idx[j]) for j in b]
                   for b in TokenBudgetSampler(val_lengths, args.micro_tokens, shuffle=False).batches()]
    sample_idx = [int(i) for i in val_idx[:: max(1, len(val_idx) // 6)][:6]]

    model = build_model(dropout=args.dropout, max_position=4096).to(device).train()
    print(f"parameters: {count_params(model) / 1e6:.1f}M")
    if args.init_from:
        ckpt_path = Path(args.init_from)
        print(f"Initializing model weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(f"Checkpoint loaded: missing={len(missing)}, unexpected={len(unexpected)}")
        if "val_loss" in ckpt:
            print(f"Prior checkpoint val loss: {ckpt['val_loss']:.6f}")
    opt = make_optimizer(model, args.lr, args.weight_decay)

    steps_per_epoch = len(train_sampler.batches(0)) // args.accum
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    print(f"steps/epoch ~{steps_per_epoch}, total {total_steps}")

    best, bad_evals, step, t0, tokens_seen = float("inf"), 0, 0, time.time(), 0
    win = {"loss": 0.0, "tok": 0, "role": defaultdict(lambda: [0.0, 0]),
           "label": defaultdict(lambda: [0.0, 0])}

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "val_loss": best, "config": model.config.to_dict()}, path)

    done = False
    for epoch in range(args.epochs):
        batches = train_sampler.batches(epoch)
        for g in range(0, len(batches) - args.accum + 1, args.accum):
            group = [collate([train_ds[i] for i in b]) for b in batches[g:g + args.accum]]
            group_tokens = sum(int((mb["labels"][:, 1:] != -100).sum()) for mb in group)
            lr = lr_at(step, total_steps, args.lr, args.warmup, args.min_lr_ratio)
            for pg in opt.param_groups:
                pg["lr"] = lr
            for mb in group:
                loss_sum, per, ntok = batch_loss(model, mb, device)
                (loss_sum / group_tokens).backward()
                for r, lb, l, k in zip(mb["roles"], mb["labels_name"], per.tolist(), ntok.tolist()):
                    for d, key in ((win["role"], r), (win["label"], lb)):
                        d[key][0] += l
                        d[key][1] += k
                win["loss"] += float(loss_sum)
                win["tok"] += int(ntok.sum())
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += sum(int(mb["input_ids"].numel()) for mb in group)

            if step % args.log_every == 0:
                tb.add_scalar("train/loss", win["loss"] / win["tok"], step)
                tb.add_scalar("train/lr", lr, step)
                tb.add_scalar("train/grad_norm", float(gnorm), step)
                tb.add_scalar("train/tokens_per_sec", tokens_seen / (time.time() - t0), step)
                for r, (s, k) in win["role"].items():
                    tb.add_scalar(f"train_role/{r}", s / k, step)
                for lb, (s, k) in win["label"].items():
                    tb.add_scalar(f"train_label/{lb}", s / k, step)
                print(f"step {step}/{total_steps} ep {epoch} loss {win['loss'] / win['tok']:.4f} "
                      f"lr {lr:.2e} gnorm {float(gnorm):.2f} "
                      f"{tokens_seen / (time.time() - t0):,.0f} tok/s", flush=True)
                win = {"loss": 0.0, "tok": 0, "role": defaultdict(lambda: [0.0, 0]),
                       "label": defaultdict(lambda: [0.0, 0])}

            if step % args.eval_every == 0 or step == total_steps:
                vloss, vrole = evaluate(model, val_ds, val_batches, device)
                tb.add_scalar("val/loss", vloss, step)
                for r, v in vrole.items():
                    tb.add_scalar(f"val_role/{r}", v, step)
                valid = sample_check(model, val_ds, sample_idx, device, tb, step)
                print(f"  eval step {step}: val loss {vloss:.4f} "
                      f"{ {r: round(v, 3) for r, v in vrole.items()} } sample valid {valid:.0%}", flush=True)
                save(run_dir / "last.pt")
                if vloss < best:
                    best, bad_evals = vloss, 0
                    save(run_dir / "best.pt")
                    save(run_dir / f"best_step_{step}.pt")
                else:
                    bad_evals += 1
                    if bad_evals >= args.patience:
                        print("early stopping")
                        done = True
            if done or step >= total_steps:
                done = True
                break
        if done:
            break
    print(f"finished: {step} steps, best val loss {best:.4f}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
