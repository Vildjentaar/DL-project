"""Comparable dataset manifests for the cover-generation project.

Two adapters produce the same record schema:

  * ``starock``      - the local städrock MIDI tree (``data/<artist>/<song>.mid``)
  * ``lmd_tagtraum`` - LMD-matched joined with Tagtraum CD2C genre labels

Both are audited with one code path, so rates and distributions can be compared
even though the datasets differ by orders of magnitude in size.  Raw MIDI stays
out of git; only the manifest (and its header) is versioned.

Usage:
  python -m songgen.data.manifest build --source starock --data data --out data/manifests
  python -m songgen.data.manifest build --source lmd_tagtraum --lmd lmd_matched.tar.gz \\
      --labels msd_tagtraum_cd2c.cls.zip --genre Rock --out data/manifests
  python -m songgen.data.manifest compare data/manifests/*.meta.json --out outputs/dataset_comparison.md
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from multiprocessing import Pool
from pathlib import Path, PurePosixPath
import struct
import tarfile
from zipfile import ZipFile, BadZipFile
import zlib

import numpy as np
import pandas as pd

from .counts import bar_edges, onsets_per_bar
from .filters import FilterParams, drop_reason
from .splits import artist_of, assign_split

GRID_TOLERANCE_16TH = 0.25
GUITAR_PROGRAMS = range(24, 32)
BASS_PROGRAMS = range(32, 40)
MIN_GUITAR_NOTES = 32
LEAD_MAX_POLY = 1.35
RHYTHM_MIN_POLY = 1.60
ALL_ROLES = frozenset({"drums", "bass", "lead", "rhythm"})
FINGERPRINT_K = 64
FUZZY_THRESHOLD = 0.5
FUZZY_BANDS = 16
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- #
# Identity helpers
# --------------------------------------------------------------------------- #
def normalize_name(text: str) -> str:
    """Casefold and keep only alphanumerics, so editions of a song collapse."""
    kept = [c for c in text.casefold() if c.isalnum()]
    return "".join(kept)


def composition_key(artist: str, title: str) -> str:
    """Cross-dataset identity key: normalized artist + title."""
    return f"{normalize_name(artist)}|{normalize_name(title)}"


def _mean_polyphony(notes) -> float:
    """Total note duration divided by the time covered by at least one note."""
    spans = sorted((n.start, n.end) for n in notes)
    covered, cur_s, cur_e = 0.0, spans[0][0], spans[0][1]
    for s, e in spans[1:]:
        if s > cur_e:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    covered += cur_e - cur_s
    total = sum(e - s for s, e in spans)
    return total / covered if covered > 0 else 0.0


def _role_for(inst, polyphony: float) -> str:
    """GM-based role hint, matching the thresholds in roles_guitar.py."""
    if inst.is_drum:
        return "drums"
    if inst.program in BASS_PROGRAMS:
        return "bass"
    if inst.program in GUITAR_PROGRAMS and len(inst.notes) >= MIN_GUITAR_NOTES:
        if polyphony <= LEAD_MAX_POLY:
            return "lead"
        if polyphony >= RHYTHM_MIN_POLY:
            return "rhythm"
    return "other"


# --------------------------------------------------------------------------- #
# One shared MIDI analysis path
# --------------------------------------------------------------------------- #
def analyze_midi(pm, composition_id: str):
    """Return (song_row, track_rows, fingerprint).

    The timing definitions mirror data/scan.py (same grid tolerance, same 4/4
    rule, same bar edges) so manifest numbers line up with the existing
    songs/tracks parquet.
    """
    song = {"composition_id": composition_id, "parse_error": ""}
    ts = pm.time_signature_changes
    song["is_4_4"] = all(t.numerator == 4 and t.denominator == 4 for t in ts) and len(ts) <= 1
    _, tempi = pm.get_tempo_changes()
    song["n_tempo_events"] = int(len(tempi))
    song["tempo_mean"] = float(np.mean(tempi)) if len(tempi) else 120.0
    song["tempo_spread"] = (
        float((tempi.max() - tempi.min()) / tempi.mean()) if len(tempi) else 0.0
    )

    end = pm.get_end_time()
    edges = bar_edges(pm.get_downbeats(), end)
    n_bars = len(edges) - 1
    song["n_bars"] = int(n_bars)
    song["duration_sec"] = float(end)

    resolution = pm.resolution
    sixteenth = resolution / 4
    track_rows, polyphonies, total_poly, off_grid, total_onsets, n_pitched = [], [], 0.0, 0, 0, 0
    for idx, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        onsets = np.array([n.start for n in inst.notes])
        ticks = np.array([pm.time_to_tick(t) for t in onsets])
        dev = np.abs(ticks - np.round(ticks / sixteenth) * sixteenth) / sixteenth
        off_grid += int((dev > GRID_TOLERANCE_16TH).sum())
        total_onsets += len(onsets)

        poly = _mean_polyphony(inst.notes)
        polyphonies.append(poly)
        total_poly += poly
        if not inst.is_drum:
            n_pitched += 1
        pitches = [n.pitch for n in inst.notes]
        track_rows.append(
            {
                "composition_id": composition_id,
                "track_idx": idx,
                "name": inst.name or "",
                "program": int(inst.program),
                "is_drum": bool(inst.is_drum),
                "n_notes": len(inst.notes),
                "pitch_min": int(min(pitches)),
                "pitch_max": int(max(pitches)),
                "mean_polyphony": poly,
                "notes_per_bar": len(inst.notes) / max(n_bars, 1),
                "role": _role_for(inst, poly),
            }
        )

    song["n_tracks"] = len(track_rows)
    song["n_nonempty_tracks"] = len(track_rows)  # key expected by filters.drop_reason
    song["n_pitched_tracks"] = n_pitched
    song["mean_polyphony"] = float(total_poly / len(polyphonies)) if polyphonies else 0.0
    song["grid_fit"] = 1.0 - off_grid / total_onsets if total_onsets else 0.0
    roles = sorted({row["role"] for row in track_rows} - {"other"})
    song["roles_present"] = roles
    song["role_hint_source"] = "gm_program_rules"
    song["has_all_four_roles"] = ALL_ROLES.issubset(roles)
    song["has_three_roles"] = len(roles) >= 3
    return song, track_rows, _fingerprint(pm)


def _fingerprint(pm, k: int = FINGERPRINT_K) -> list[int]:
    """Bottom-k MinHash over transposition-invariant 4-note shingles.

    A shingle is three consecutive (pitch interval, onset gap) pairs.  Longer
    shingles matter: 2-note shingles come from a tiny vocabulary, so unrelated
    pop songs share most of their smallest hashes and MinHash overestimates
    similarity badly.
    """
    tokens = set()
    step = max(pm.resolution / 4, 1.0)  # sixteenth-note grid in ticks
    for inst in pm.instruments:
        if inst.is_drum or len(inst.notes) < 4:
            continue
        notes = sorted((pm.time_to_tick(n.start), n.pitch) for n in inst.notes)
        quantized = [(int(round(tick / step)), pitch) for tick, pitch in notes]
        window = []
        for q, p in quantized:
            if window and q - window[-1][0] > 16:  # rest: phrase breaks
                window.clear()
            window.append((q, p))
            window = window[-4:]
            if len(window) < 4:
                continue
            pairs = [(b[1] - a[1], b[0] - a[0]) for a, b in zip(window, window[1:])]
            if any(gap <= 0 for _, gap in pairs):
                continue
            tokens.add(zlib.crc32(struct.pack("<iiiiii", *(v for pair in pairs for v in pair))))
    return heapq.nsmallest(k, tokens)


def _parse_one(data: bytes, composition_id: str):
    import warnings

    import pretty_midi

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = pretty_midi.PrettyMIDI(_bytes_io(data))
        return analyze_midi(pm, composition_id)
    except Exception as exc:  # corrupt MIDI is a normal drop reason
        song = {
            "composition_id": composition_id,
            "parse_error": f"{type(exc).__name__}: {exc}"[:200],
            "is_4_4": False,
            "n_tempo_events": 0,
            "tempo_mean": 0.0,
            "tempo_spread": 0.0,
            "n_bars": 0,
            "duration_sec": 0.0,
            "n_tracks": 0,
            "n_nonempty_tracks": 0,
            "n_pitched_tracks": 0,
            "mean_polyphony": 0.0,
            "grid_fit": 0.0,
            "roles_present": [],
            "role_hint_source": "gm_program_rules",
            "has_all_four_roles": False,
            "has_three_roles": False,
        }
        return song, [], []


def _bytes_io(data: bytes):
    from io import BytesIO

    return BytesIO(data)


def _starock_job(job):
    path, rel = job
    data = path.read_bytes()
    song, tracks, fingerprint = _parse_one(data, rel)
    song["source_sha256"] = sha256(data).hexdigest()
    return song, tracks, fingerprint


# --------------------------------------------------------------------------- #
# Fuzzy near-duplicate clustering (MinHash LSH + bottom-k Jaccard)
# --------------------------------------------------------------------------- #
def _jaccard_bottomk(a: list[int], b: list[int], k: int = FINGERPRINT_K) -> float:
    union = sorted(set(a) | set(b))[:k]
    if not union:
        return 0.0
    both = set(a) & set(b)
    return sum(token in both for token in union) / len(union)


def fuzzy_clusters(fingerprints: dict[str, list[int]], threshold: float = FUZZY_THRESHOLD,
                   bands: int = FUZZY_BANDS) -> dict[str, str]:
    """Union-find clusters of near-duplicate compositions.

    Returns {composition_id: cluster_representative} for clustered rows only.
    """
    rows = max(FINGERPRINT_K // bands, 1)
    buckets: dict[tuple, list[str]] = defaultdict(list)
    for cid, sig in fingerprints.items():
        if not sig:
            continue
        for band in range(bands):
            key = tuple(sig[band * rows:(band + 1) * rows])
            if len(key) == rows:
                buckets[key].append(cid)

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent.setdefault(ra, ra)
            parent.setdefault(rb, rb)
            parent[max(ra, rb)] = min(ra, rb)

    for members in buckets.values():
        if len(members) < 2 or len(members) > 64:  # skip degenerate bands
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if find(a) == find(b):
                    continue
                if _jaccard_bottomk(fingerprints[a], fingerprints[b]) >= threshold:
                    union(a, b)
    return {cid: find(cid) for cid in parent}


# --------------------------------------------------------------------------- #
# städrock adapter
# --------------------------------------------------------------------------- #
def _starock_results(jobs, workers: int):
    if workers <= 1:  # sequential path keeps unit tests off multiprocessing
        for job in jobs:
            yield _starock_job(job)
        return
    with Pool(workers) as pool:
        yield from pool.imap(_starock_job, jobs, chunksize=16)


def build_starock(data_dir: Path, out_dir: Path, version: str, limit: int | None,
                  workers: int, params: FilterParams, fuzzy: bool) -> dict:
    files = sorted(
        p for p in list(data_dir.rglob("*.mid")) + list(data_dir.rglob("*.midi")) if p.is_file()
    )
    if limit:
        files = files[:limit]
    jobs = [(p, p.relative_to(data_dir).as_posix()) for p in files]
    print(f"Scanning {len(jobs)} städrock files with {workers} workers")

    songs, tracks, fingerprints = [], [], {}
    for i, (song, trows, fp) in enumerate(_starock_results(jobs, workers), 1):
        songs.append(song)
        tracks.extend(trows)
        if fp:
            fingerprints[song["composition_id"]] = fp
        if i % 2000 == 0:
            print(f"  {i}/{len(jobs)}")

    for song in songs:
        rel = song["composition_id"]
        artist = rel.split("/")[0]
        title = PurePosixPath(rel).stem
        song["artist"] = artist
        song["title"] = title
        song["composition_key"] = composition_key(artist, title)
        song["genre_label"] = None
        song["split"] = assign_split(artist_of(rel))
    return _finalize("starock", songs, tracks, fingerprints, out_dir, version, fuzzy,
                     source={"data": str(data_dir)}, params=params)


# --------------------------------------------------------------------------- #
# LMD-matched + Tagtraum adapter
# --------------------------------------------------------------------------- #
TRACK_ID = __import__("re").compile(r"TR[A-Z0-9]{16}")


def genre_ids(path: Path, genre: str) -> set[str]:
    with ZipFile(path) as archive:
        entries = [
            name for name in archive.namelist()
            if PurePosixPath(name).name == "msd_tagtraum_cd2c.cls"
        ]
        if len(entries) != 1:
            raise ValueError("Expected one msd_tagtraum_cd2c.cls entry in the Tagtraum ZIP")
        with archive.open(entries[0]) as labels:
            ids = set()
            for line in labels:
                line = line.decode("utf-8-sig").strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split(maxsplit=1)
                if (len(fields) == 2 and TRACK_ID.fullmatch(fields[0])
                        and fields[1].casefold() == genre.casefold()):
                    ids.add(fields[0])
    return ids


def matching_members(path: Path, track_ids: set[str]) -> dict[str, str]:
    """One stable edition per track ID (fully joined unless --limit is given)."""
    matches: dict[str, str] = {}
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            track_id = name.parent.name
            if name.suffix.lower() not in {".mid", ".midi"} or track_id not in track_ids:
                continue
            earlier = matches.get(track_id)
            if earlier is None or member.name < earlier:
                matches[track_id] = member.name
    return matches


def build_lmd(lmd: Path, labels: Path, genre: str, out_dir: Path, version: str,
              limit: int | None, seed: int, params: FilterParams, fuzzy: bool) -> dict:
    ids = genre_ids(labels, genre)
    matches = matching_members(lmd, ids) if ids else {}
    if not matches:
        raise ValueError(f"No LMD-matched track IDs found for genre {genre!r}")
    selected = sorted(matches, key=lambda tid: sha256(f"{seed}:{tid}".encode()).digest())
    if limit:
        selected = selected[:limit]
    wanted = {matches[tid]: tid for tid in selected}
    print(f"Tagtraum {genre}: {len(ids)} IDs, {len(matches)} matched, auditing {len(wanted)}")

    songs, tracks, fingerprints = [], [], {}
    with tarfile.open(lmd, "r|*") as archive:
        for member in archive:
            if member.name not in wanted or not member.isfile():
                continue
            track_id = wanted.pop(member.name)
            with archive.extractfile(member) as stream:
                data = stream.read()
            song, trows, fp = _parse_one(data, track_id)
            song["source_sha256"] = sha256(data).hexdigest()
            song["artist"] = ""
            song["title"] = ""
            song["composition_key"] = track_id
            song["genre_label"] = genre
            song["split"] = assign_split(track_id)
            songs.append(song)
            tracks.extend(trows)
            if fp:
                fingerprints[track_id] = fp
            if len(songs) % 500 == 0:
                print(f"  {len(songs)}/{len(selected)}")
            if not wanted:
                break
    if wanted:
        raise ValueError("MIDI archive changed between indexing and reading")
    return _finalize("lmd_tagtraum", songs, tracks, fingerprints, out_dir, version, fuzzy,
                     source={"lmd_matched": str(lmd), "tagtraum": str(labels), "genre": genre},
                     params=params)


# --------------------------------------------------------------------------- #
# Manifest writing
# --------------------------------------------------------------------------- #
def _finalize(dataset: str, songs: list[dict], tracks: list[dict],
              fingerprints: dict[str, list[int]], out_dir: Path, version: str,
              fuzzy: bool, source: dict, params: FilterParams) -> dict:
    params_dict = {
        "min_bars": params.min_bars, "max_bars": params.max_bars,
        "max_tempo_spread": params.max_tempo_spread,
        "min_grid_fit": params.min_grid_fit, "min_active_tracks": params.min_active_tracks,
    }
    for song in songs:
        if not song.get("parse_error"):
            song["drop_reason"] = drop_reason(song, params) or ""
        else:
            song["drop_reason"] = "parse_error"
        song["status"] = "kept" if not song["drop_reason"] else "dropped"

    clusters = fuzzy_clusters(fingerprints) if fuzzy else {}
    for song in songs:
        song["dedupe_group"] = clusters.get(song["composition_id"], "")

    out_dir.mkdir(parents=True, exist_ok=True)
    songs_path = out_dir / f"{dataset}-{version}.songs.parquet"
    tracks_path = out_dir / f"{dataset}-{version}.tracks.parquet"
    meta_path = out_dir / f"{dataset}-{version}.meta.json"

    songs_df = pd.DataFrame(songs)
    tracks_df = pd.DataFrame(tracks)
    songs_df.to_parquet(songs_path, index=False)
    tracks_df.to_parquet(tracks_path, index=False)

    def _digest(path: Path) -> str:
        return sha256(path.read_bytes()).hexdigest()

    kept = songs_df[songs_df.status == "kept"] if len(songs_df) else songs_df
    meta = {
        "dataset": dataset,
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "source": source,
        "seed": None,
        "counts": {
            "compositions": int(len(songs_df)),
            "kept": int(kept.shape[0]),
            "tracks": int(len(tracks_df)),
            "parse_errors": int((songs_df.get("drop_reason", pd.Series(dtype=str)) == "parse_error").sum()),
            "fuzzy_clusters": len(set(clusters.values())) if clusters else 0,
        },
        "filter_params": params_dict,
        "files": {
            "songs": {"name": songs_path.name, "sha256": _digest(songs_path)},
            "tracks": {"name": tracks_path.name, "sha256": _digest(tracks_path)},
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {songs_path.name}, {tracks_path.name}, {meta_path.name}")
    return meta


# --------------------------------------------------------------------------- #
# Comparison report
# --------------------------------------------------------------------------- #
def _metrics(songs: pd.DataFrame) -> dict:
    if songs.empty:
        return {}
    kept = songs[songs.status == "kept"]
    n = len(songs)
    bars = kept.n_bars if len(kept) else pd.Series(dtype=float)
    dup = songs.source_sha256.duplicated().sum() if "source_sha256" in songs else 0
    near = (songs.dedupe_group != "").sum() if "dedupe_group" in songs else 0
    return {
        "compositions": n,
        "parse_ok_rate": float((songs.drop_reason != "parse_error").mean()),
        "kept_rate": float((songs.status == "kept").mean()),
        "four_four_stable_rate": float(songs.is_4_4.mean()),
        "three_roles_rate": float(songs.has_three_roles.mean()),
        "all_four_roles_rate": float(songs.has_all_four_roles.mean()),
        "mean_tracks": float(songs.n_tracks.mean()),
        "mean_pitched_tracks": float(songs.n_pitched_tracks.mean()),
        "mean_polyphony": float(songs.mean_polyphony.mean()),
        "median_bars": float(bars.median()) if len(bars) else 0.0,
        "p90_bars": float(bars.quantile(0.9)) if len(bars) else 0.0,
        "exact_duplicate_rate": float(dup / n),
        "near_duplicate_rate": float(near / n),
    }


_ROW_LABELS = {
    "compositions": "Compositions",
    "parse_ok_rate": "Parse-ok rate",
    "kept_rate": "Kept after filters",
    "four_four_stable_rate": "Stable 4/4 rate",
    "three_roles_rate": "≥3 roles",
    "all_four_roles_rate": "All 4 roles",
    "mean_tracks": "Mean tracks",
    "mean_pitched_tracks": "Mean pitched tracks",
    "mean_polyphony": "Mean polyphony",
    "median_bars": "Median bars",
    "p90_bars": "P90 bars",
    "exact_duplicate_rate": "Exact duplicate rate",
    "near_duplicate_rate": "Near duplicate rate",
}


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def compare(meta_paths: list[Path], out: Path) -> None:
    datasets = []
    for meta_path in meta_paths:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        songs_path = meta_path.parent / meta["files"]["songs"]["name"]
        songs = pd.read_parquet(songs_path)
        datasets.append((meta, songs, _metrics(songs)))

    names = [meta["dataset"] for meta, _, _ in datasets]
    lines = ["# Dataset comparison", "", f"Datasets: {', '.join(names)}", "",
             "| Metric | " + " | ".join(names) + " |",
             "| --- | " + " | ".join("---:" for _ in names) + " |"]
    for key, label in _ROW_LABELS.items():
        cells = [_fmt(metrics.get(key, "-")) for _, _, metrics in datasets]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    overlaps = []
    for i in range(len(datasets)):
        for j in range(i + 1, len(datasets)):
            a = set(datasets[i][1].composition_key) if datasets[i][1].shape[0] else set()
            b = set(datasets[j][1].composition_key) if datasets[j][1].shape[0] else set()
            shared_sha = (
                set(datasets[i][1].source_sha256) & set(datasets[j][1].source_sha256)
                if "source_sha256" in datasets[i][1] and "source_sha256" in datasets[j][1]
                else set()
            )
            overlaps.append(
                f"- {names[i]} vs {names[j]}: "
                f"{len(a & b)} shared composition keys, {len(shared_sha)} identical files"
            )
    lines += ["", "## Overlap", "", *overlaps, "",
              "## Decision rubric", "",
              "| Plan role | Rule |", "| --- | --- |",
              "| Target-style training | maximize parse-ok × role coverage × stable 4/4 |",
              "| Motif development | maximize genre breadth × motif candidate rate; relax meter |",
              "| Held-out evaluation | quality threshold, zero cross-dataset overlap, composition-level unseen |",
              ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build one dataset manifest")
    build.add_argument("--source", choices=["starock", "lmd_tagtraum"], required=True)
    build.add_argument("--out", type=Path, default=Path("data/manifests"))
    build.add_argument("--version", default="v1")
    build.add_argument("--limit", type=int, default=None,
                       help="cap files; omit for the full dataset (LMD is fully joined by default)")
    build.add_argument("--workers", type=int, default=8)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--no-fuzzy", dest="fuzzy", action="store_false", default=True)
    build.add_argument("--data", type=Path, default=Path("data"))
    build.add_argument("--lmd", type=Path, default=Path("lmd_matched.tar.gz"))
    build.add_argument("--labels", type=Path, default=Path("msd_tagtraum_cd2c.cls.zip"))
    build.add_argument("--genre", default="Rock")

    cmp_ = sub.add_parser("compare", help="compare two or more manifests")
    cmp_.add_argument("meta", type=Path, nargs="+")
    cmp_.add_argument("--out", type=Path, default=Path("outputs/dataset_comparison.md"))

    args = ap.parse_args()
    params = FilterParams()
    if args.command == "build":
        if args.source == "starock":
            build_starock(args.data, args.out, args.version, args.limit,
                          args.workers, params, args.fuzzy)
        else:
            build_lmd(args.lmd, args.labels, args.genre, args.out, args.version,
                      args.limit, args.seed, params, args.fuzzy)
    else:
        compare(args.meta, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
