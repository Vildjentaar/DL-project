"""Dataset over the token store (S7). Context is assembled on the fly.

Each item is one (song, chunk, role) target. REF is the nearest earlier chunk
of the same song with the same label and role; CTX holds the roles generated
earlier in the role order for the same chunk; PREV is the last 2 bars of this
role in the immediately preceding chunk. In training, REF and each CTX role are
randomly dropped so the model copes with absent context.

Report: python -m songgen.tokens.dataset --root data/tokens
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import vocab as V
from .encode import Cond, assemble_example

PREV_BARS = 2


def _last_bars(toks: np.ndarray, n: int) -> np.ndarray:
    """Tokens of the last n bars (slice from the n-th BAR token from the end)."""
    bar_pos = np.flatnonzero(toks == V.BAR)
    return toks[bar_pos[max(len(bar_pos) - n, 0)]:]


class ChunkRoleDataset:
    def __init__(self, root, split: str, max_len: int = 4096, train: bool = False,
                 ref_dropout: float = 0.5, ctx_dropout: float = 0.3,
                 use_ref: bool = True, use_prev: bool = True, seed: int = 0,
                 target_roles: list[str] | tuple[str, ...] | None = None):
        import pandas as pd

        root = Path(root)
        self.bars = np.memmap(root / "bars.bin", dtype=np.uint16, mode="r")
        roles = pd.read_parquet(root / "roles_tok.parquet")
        chunks = pd.read_parquet(root / "chunks_tok.parquet")
        self.max_len, self.train, self.split = max_len, train, split
        self.ref_dropout, self.ctx_dropout = ref_dropout, ctx_dropout
        self.use_ref, self.use_prev = use_ref, use_prev
        self.target_roles = tuple(target_roles) if target_roles else None
        self.rng = np.random.default_rng(seed)

        self.chunk = {(r.song_id, r.chunk_idx): r for r in chunks.itertuples()}
        self.tok = {(r.song_id, r.chunk_idx, r.role): (r.offset, r.length, r.density_bucket)
                    for r in roles.itertuples()}
        self.active: dict[tuple, list[str]] = {}
        for (s, c, role) in self.tok:
            self.active.setdefault((s, c), []).append(role)
        self.song_chunks: dict[str, list[int]] = {}
        for (s, c) in self.chunk:
            self.song_chunks.setdefault(s, []).append(c)
        for lst in self.song_chunks.values():
            lst.sort()

        self.items = [k for k in self.tok if self.chunk[(k[0], k[1])].split == split
                      and (self.target_roles is None or k[2] in self.target_roles)]
        self.items.sort()
        self.dropped_too_long = 0
        kept = []
        for k in self.items:
            if self._min_len(k) <= max_len:
                kept.append(k)
            else:
                self.dropped_too_long += 1
        self.items = kept

    # -- helpers ----------------------------------------------------------
    def _slice(self, key) -> np.ndarray:
        off, ln, _ = self.tok[key]
        return np.asarray(self.bars[off:off + ln])

    def _min_len(self, key) -> int:
        return 32 + self.tok[key][1]  # BOS + COND(~21) + TGT + EOS + margin

    def _find_ref(self, song, idx, role, label):
        for j in reversed([c for c in self.song_chunks[song] if c < idx]):
            if self.chunk[(song, j)].label == label and (song, j, role) in self.tok:
                return (song, j, role)
        return None

    def _pieces(self, key, drop: bool):
        song, idx, role = key
        c = self.chunk[(song, idx)]
        ref = None
        if self.use_ref and not (drop and self.rng.random() < self.ref_dropout):
            rk = self._find_ref(song, idx, role, c.label)
            ref = self._slice(rk).tolist() if rk else None
        ctx = {}
        for r in V.ROLES[: V.ROLES.index(role)]:
            if (song, idx, r) in self.tok and not (drop and self.rng.random() < self.ctx_dropout):
                ctx[r] = self._slice((song, idx, r)).tolist()
        prev = None
        if self.use_prev and (song, idx - 1, role) in self.tok:
            prev = _last_bars(self._slice((song, idx - 1, role)), PREV_BARS).tolist()
        return c, ref, ctx, prev

    def _example(self, key, drop: bool):
        c, ref, ctx, prev = self._pieces(key, drop)
        cond = Cond(
            role=key[2], label=c.label, first=bool(c.first), intensity=float(c.intensity),
            density_bucket=int(self.tok[key][2]), tempo_bucket=int(c.tempo_bucket),
            mode=c.mode, n_bars=int(c.n_bars),
            mask={r: r in self.active[(key[0], key[1])] for r in V.ROLES},
        )
        return assemble_example(cond, self._slice(key).tolist(), ref, ctx, prev, self.max_len)

    # -- torch-style interface ---------------------------------------------
    def __len__(self):
        return len(self.items)

    def __getitem__(self, i: int):
        import torch

        ex = self._example(self.items[i], drop=self.train)
        ids = torch.tensor(ex.tokens, dtype=torch.long)
        labels = ids.clone()
        labels[: ex.target_start] = -100
        c = self.chunk[(self.items[i][0], self.items[i][1])]
        return {"input_ids": ids, "labels": labels, "role": self.items[i][2],
                "label": c.label, "target_start": ex.target_start}

    def full_lengths(self, cache_dir=None) -> np.ndarray:
        """Upper-bound length of every item (all context kept, no dropout).
        Cached next to the token store; the cache is ignored if the store is newer."""
        cache = None
        if cache_dir is not None:
            roles_suffix = f"_{'_'.join(self.target_roles)}" if self.target_roles else ""
            cache = Path(cache_dir) / f"lengths_{self.split}_{int(self.use_ref)}{int(self.use_prev)}{roles_suffix}.npy"
            store = Path(cache_dir) / "roles_tok.parquet"
            if cache.exists() and cache.stat().st_mtime > store.stat().st_mtime:
                arr = np.load(cache)
                if len(arr) == len(self.items):
                    return arr
        out = np.zeros(len(self.items), dtype=np.int32)
        for i, k in enumerate(self.items):
            c, ref, ctx, prev = self._pieces(k, drop=False)
            n = 32 + self.tok[k][1] + sum(len(v) + 1 for v in ctx.values())
            n += (len(ref) + 1 if ref else 0) + (len(prev) + 1 if prev else 0)
            out[i] = min(n, self.max_len)
        if cache is not None:
            np.save(cache, out)
        return out


def collate(batch):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), V.PAD, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L], labels[i, :L], attn[i, :L] = b["input_ids"], b["labels"], 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attn,
            "roles": [b["role"] for b in batch], "labels_name": [b["label"] for b in batch]}


class TokenBudgetSampler:
    """Batches whose padded size (n_items * longest item) stays under max_tokens.
    Items are shuffled, cut into buckets, sorted by length inside each bucket,
    packed greedily, and the batch order is shuffled."""

    def __init__(self, lengths, max_tokens: int, bucket_size: int = 4096,
                 shuffle: bool = True, seed: int = 0):
        self.L = np.asarray(lengths)
        self.max_tokens, self.bucket, self.shuffle, self.seed = max_tokens, bucket_size, shuffle, seed

    def batches(self, epoch: int = 0) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + epoch)
        idx = rng.permutation(len(self.L)) if self.shuffle else np.arange(len(self.L))
        out: list[list[int]] = []
        for s in range(0, len(idx), self.bucket):
            part = idx[s:s + self.bucket]
            part = part[np.argsort(self.L[part], kind="stable")]
            cur: list[int] = []
            mx = 0
            for j in part:
                length = int(self.L[j])
                if cur and max(mx, length) * (len(cur) + 1) > self.max_tokens:
                    out.append(cur)
                    cur, mx = [], 0
                cur.append(int(j))
                mx = max(mx, length)
            if cur:
                out.append(cur)
        if self.shuffle:
            order = rng.permutation(len(out))
            out = [out[i] for i in order]
        return out


class LengthBucketSampler:
    """Batches of similar length: shuffle, cut into buckets of `bucket` batches,
    sort each bucket by length, then shuffle the batch order."""

    def __init__(self, lengths, batch_size: int, bucket: int = 50, seed: int = 0):
        self.lengths, self.bs, self.bucket = np.asarray(lengths), batch_size, bucket
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        idx = self.rng.permutation(len(self.lengths))
        size = self.bs * self.bucket
        batches = []
        for s in range(0, len(idx), size):
            part = idx[s:s + size]
            part = part[np.argsort(self.lengths[part], kind="stable")]
            batches += [part[j:j + self.bs].tolist() for j in range(0, len(part), self.bs)]
        for j in self.rng.permutation(len(batches)):
            yield batches[j]

    def __len__(self):
        return -(-len(self.lengths) // self.bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/tokens"))
    ap.add_argument("--max-len", type=int, default=4096)
    a = ap.parse_args()
    print(f"vocab size: {V.VOCAB_SIZE}")
    for split in ("train", "val", "test"):
        ds = ChunkRoleDataset(a.root, split, a.max_len)
        if not len(ds):
            continue
        L = ds.full_lengths()
        print(f"{split}: {len(ds)} items, dropped (target too long): {ds.dropped_too_long}, "
              f"full-context length mean {L.mean():.0f} p95 {np.percentile(L, 95):.0f} "
              f"max {L.max()}, over {a.max_len}: {(L > a.max_len).mean():.2%}")
        if split == "train":
            total = int(L.sum())
            print(f"  ~{total:,} tokens per epoch (full context) "
                  f"-> {total / 40000 / 3600:.1f} h at 40k tok/s")


if __name__ == "__main__":
    main()
