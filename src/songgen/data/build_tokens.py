"""Build the token store from MIDI, picks, keys and chunks (S7).

For every chunk and every picked role that has notes in it, the role's bars are
quantized to the 16th grid, transposed to C major / A minor (not drums), encoded
and appended to one flat uint16 file. Context blocks (REF/CTX/PREV) are NOT
stored; the dataset assembles them on the fly so context dropout is possible.

Outputs in --out:
  bars.bin          uint16 tokens
  roles_tok.parquet song_id, chunk_idx, role, offset, length, n_events, density_bucket
  chunks_tok.parquet chunk metadata (+ mode) for chunks with at least one active role
  density_edges.json per-role quantile edges, computed on the train split only

Usage: python -m songgen.data.build_tokens [--limit N]
"""

from __future__ import annotations

import argparse
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..tokens import vocab as V
from ..tokens.encode import Event, encode_bars, normalize_events
from .chunks import bucketize, density_edges
from .counts import bar_edges
from .drums import gm_to_class


def quantize_notes(notes, edges, is_drum: bool, shift: int) -> dict[int, list[Event]]:
    """Notes -> {absolute bar: [Event(bar, pos, value, dur16)]} on the 16th grid."""
    n_bars = len(edges) - 1
    out: dict[int, list[Event]] = {}
    for n in notes:
        b = int(np.searchsorted(edges, n.start + 1e-9, side="right")) - 1
        if not (0 <= b < n_bars):
            continue
        bar_len = edges[b + 1] - edges[b]
        if bar_len <= 0:
            continue
        pos = int(round((n.start - edges[b]) / bar_len * V.N_POS))
        if pos >= V.N_POS:
            b, pos = b + 1, 0
            if b >= n_bars:
                continue
            bar_len = edges[b + 1] - edges[b]
        dur = max(1, int(round((n.end - n.start) / (bar_len / V.N_POS))))
        value = gm_to_class(n.pitch) if is_drum else n.pitch + shift
        if not is_drum and not (0 <= value <= 127):
            continue
        out.setdefault(b, []).append(Event(b, pos, value, dur))
    return out


def _work(args):
    path, song_id, shift, chunk_specs, picks = args
    try:
        import pretty_midi

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(str(path))
        edges = bar_edges(pm.get_downbeats(), pm.get_end_time())
        per_role: dict[str, dict[int, list[Event]]] = {}
        for role, idxs in picks.items():
            ev: dict[int, list[Event]] = {}
            for ti in idxs:
                inst = pm.instruments[ti]
                for b, lst in quantize_notes(inst.notes, edges, role == "drums", shift).items():
                    ev.setdefault(b, []).extend(lst)
            per_role[role] = ev

        rows = []
        for chunk_idx, start, end in chunk_specs:
            n_bars = end - start
            for role in V.ROLES:
                if role not in per_role:
                    continue
                evs = [Event(b - start, e.pos, e.value, e.dur)
                       for b in range(start, end) for e in per_role[role].get(b, [])]
                evs = normalize_events(role, evs, n_bars)
                if not evs:
                    continue
                toks = np.asarray(encode_bars(role, evs, n_bars), dtype=np.uint16)
                rows.append((chunk_idx, role, toks, len(evs)))
        return song_id, rows
    except Exception as exc:
        return song_id, f"{type(exc).__name__}: {exc}"


def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=Path("data/parquet"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/tokens"))
    ap.add_argument("--picks", type=str, default="picks.parquet",
                    help="picks file inside --parquet (e.g. picks_guitar_v1.parquet)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    chunks = pd.read_parquet(a.parquet / "chunks.parquet")
    keys = pd.read_parquet(a.parquet / "keys.parquet").set_index("song_id")
    picks = pd.read_parquet(a.parquet / a.picks)
    pick_map: dict[str, dict[str, list[int]]] = {}
    for r in picks.itertuples():
        pick_map.setdefault(r.song_id, {})[r.role] = [int(x) for x in r.track_idxs]

    chunks["chunk_idx"] = chunks.groupby("song_id", sort=False).cumcount()
    song_ids = [s for s in chunks.song_id.unique() if s in keys.index and s in pick_map]
    if a.limit:
        song_ids = song_ids[: a.limit]
    by_song = {s: g for s, g in chunks[chunks.song_id.isin(song_ids)].groupby("song_id", sort=False)}
    jobs = [
        (a.data / s, s, int(keys.loc[s, "shift"]),
         list(zip(g.chunk_idx, g.start_bar, g.end_bar)), pick_map[s])
        for s, g in by_song.items()
    ]
    print(f"building tokens for {len(jobs)} songs")

    a.out.mkdir(parents=True, exist_ok=True)
    role_rows, offset, errors = [], 0, 0
    with open(a.out / "bars.bin", "wb") as f, Pool(a.workers) as pool:
        for i, (song_id, rows) in enumerate(pool.imap(_work, jobs, chunksize=8), 1):
            if isinstance(rows, str):
                errors += 1
                continue
            for chunk_idx, role, toks, n_events in rows:
                f.write(toks.tobytes())
                role_rows.append({"song_id": song_id, "chunk_idx": chunk_idx, "role": role,
                                  "offset": offset, "length": len(toks), "n_events": n_events})
                offset += len(toks)
            if i % 1000 == 0:
                print(f"  {i}/{len(jobs)}")
    print(f"{errors} songs failed, {offset:,} tokens written")

    roles = pd.DataFrame(role_rows)
    ck = chunks.merge(roles[["song_id", "chunk_idx"]].drop_duplicates(), on=["song_id", "chunk_idx"])
    ck["mode"] = ck.song_id.map(keys["mode"])
    roles = roles.merge(ck[["song_id", "chunk_idx", "n_bars", "split"]], on=["song_id", "chunk_idx"])
    roles["notes_per_bar"] = roles.n_events / roles.n_bars

    edges = {}
    for role in V.ROLES:
        vals = roles[(roles.role == role) & (roles.split == "train")].notes_per_bar
        if len(vals):
            edges[role] = density_edges(vals, V.N_DENSITY)
    roles["density_bucket"] = [bucketize(v, edges[r]) for v, r in zip(roles.notes_per_bar, roles.role)]
    (a.out / "density_edges.json").write_text(json.dumps(edges, indent=2))
    roles.drop(columns=["notes_per_bar", "n_bars", "split"]).to_parquet(a.out / "roles_tok.parquet", index=False)
    ck.to_parquet(a.out / "chunks_tok.parquet", index=False)

    roles["tok_per_bar"] = roles.length / roles.n_bars
    print("\ntokens per bar per role:")
    print(roles.groupby("role").tok_per_bar.describe(percentiles=[.5, .95])
          [["mean", "50%", "95%", "max"]].round(1).to_string())
    print("\ntarget role-chunks per split:", roles.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
