"""Prepare bounded shards from the local MIDI collections for band training."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import re
from struct import unpack_from
from zipfile import ZipFile

import duckdb
from mido.midifiles.meta import KeySignatureError
import numpy as np

from songgen.cover.band_plan import STYLES, monophonic
from songgen.cover.gigamidi_band_data import METAL_EXTENDED, ROCK, usable_windows
from songgen.cover.pilot_data import choose_roles, read_parts


def fingerprints(notes):
    intervals = [(p2 - p1, t2 - t1) for (t1, p1, _), (t2, p2, _) in zip(notes, notes[1:])]
    return (tuple(intervals[i:i + 11]) for i in range(len(intervals) - 10))


def load_worker(phrases):
    global held_out
    held_out = phrases


def varlen(raw, offset):
    value = 0
    while True:
        byte = raw[offset]
        offset += 1
        value = (value << 7) | (byte & 127)
        if byte < 128:
            return value, offset


def read_note_parts(raw):
    """Read standard SMF note data without allocating control-change objects."""
    if raw[:4] != b"MThd" or len(raw) < 14:
        return read_parts(raw)
    header_size, format_type, tracks, tpqn = unpack_from(">IHHh", raw, 4)
    if format_type == 2 or tpqn <= 0:
        return {}
    cursor = 8 + header_size
    parts = {}
    for track in range(tracks):
        if cursor + 8 > len(raw):
            raise EOFError("Truncated MIDI track header")
        if raw[cursor:cursor + 4] != b"MTrk":
            return read_parts(raw)
        end = cursor + 8 + unpack_from(">I", raw, cursor + 4)[0]
        if end > len(raw):
            return read_parts(raw)
        cursor += 8
        time = status = 0
        name = None
        programs = [0] * 16
        active = defaultdict(deque)
        events = defaultdict(list)
        while cursor < end:
            delta, cursor = varlen(raw, cursor)
            time += delta
            byte = raw[cursor]
            if byte >= 128:
                message = byte
                cursor += 1
                if byte != 255:
                    status = byte
            else:
                message = status
            kind = message >> 4
            if message == 255:
                meta = raw[cursor]
                size, cursor = varlen(raw, cursor + 1)
                if meta == 3 and name is None:
                    name = raw[cursor:cursor + size].decode("latin-1").casefold()
                elif meta == 88:
                    if size < 4:
                        return read_parts(raw)
                    if raw[cursor:cursor + 2] != b"\x04\x02":
                        return {}
                elif meta == 89 and (size != 2 or raw[cursor] not in (*range(8), *range(249,256))
                                     or raw[cursor + 1] > 1):
                    return read_parts(raw)
                cursor += size
                continue
            if message in (240, 247):
                size, cursor = varlen(raw, cursor)
                cursor += size
                continue
            if not 8 <= kind <= 14:
                return read_parts(raw)
            channel = message & 15
            note = raw[cursor]
            cursor += 1
            if kind in (12, 13):
                if note >= 128:
                    return read_parts(raw)
                if kind == 12:
                    programs[channel] = note
                continue
            velocity = raw[cursor]
            cursor += 1
            if note >= 128 or velocity >= 128:
                return read_parts(raw)
            if kind == 9 and velocity:
                active[channel, note].append((time, programs[channel]))
            elif kind in (8, 9) and active.get((channel, note)):
                start, program = active[channel, note].popleft()
                pos = (start * 8 + tpqn) // (2 * tpqn)
                duration = max(1, ((time - start) * 8 + tpqn) // (2 * tpqn))
                events[channel, program].append((pos, note, duration))
        if cursor != end:
            return read_parts(raw)
        for (channel, program), notes in events.items():
            parts[track, channel, program, name or ""] = notes
    return parts


def extract(item):
    digest, identity, style, raw = item
    try:
        parts = read_note_parts(raw)
        has_drums = any(key[1] == 9 for key in parts)
        tracks = choose_roles(parts, require_drums=False)
        if tracks is None:
            return "meter_or_roles", None
        lead = monophonic(tracks["lead"])
        if any(phrase in held_out for phrase in fingerprints(lead)):
            return "held_out_phrase", None
        # Hash relative lead intervals so duplicate arrangements cannot cross corpora.
        signature = sha256(repr(tuple((p2 - p1, t2 - t1) for
                            (t1, p1, _), (t2, p2, _) in zip(lead, lead[1:]))).encode()).hexdigest()
        windows = [(x, chord, groove) for _, _, x, chord, groove in usable_windows(tracks, drums_observed=has_drums)]
        if not windows:
            return "no_window", None
        return "usable", (digest, identity, signature, style, windows)
    except (OSError, EOFError, ValueError, IndexError, KeyError, KeySignatureError, OverflowError, ZeroDivisionError):
        return "parse_error", None


def normalized(value):
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def song(artist, title):
    return f"{artist}:{title}" if artist and title else ""


def genre(curated, scraped, catalogs):
    if curated.strip(" []"):
        rock = bool(re.search(ROCK, curated))
        metal = bool(re.search(METAL_EXTENDED, curated))
        if rock or metal:
            return "unknown" if rock and metal else "metal" if metal else "rock"
        return "unknown"
    rock = sum(bool(re.search(ROCK, value)) for value in catalogs) >= 2
    metal = sum(bool(re.search(METAL_EXTENDED, value)) for value in catalogs) >= 2
    if not (rock or metal):
        rock, metal = bool(re.search(ROCK, scraped)), bool(re.search(METAL_EXTENDED, scraped))
    return "unknown" if rock == metal else "metal" if metal else "rock"


def metadata(db, root):
    db.execute("""CREATE TEMP TABLE labels AS SELECT md5, lower(coalesce(music_styles_curated,'')) curated,
               lower(coalesce(music_style_scraped,'')) scraped,
               lower(coalesce(music_style_audio_text_Discogs,'')) discogs,
               lower(coalesce(music_style_audio_text_Lastfm,'')) lastfm,
               lower(coalesce(music_style_audio_text_Tagtraum,'')) tagtraum, artist, title
               FROM read_csv(?, all_varchar=true)
               WHERE artist IS NOT NULL OR music_style_scraped IS NOT NULL OR music_styles_curated IS NOT NULL""",
               [str(root / "Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv")])


def gigamidi_batches(db, root, *, legacy_only=False):
    files = sorted(str(p) for p in root.glob("v2.0.0/*/*.parquet"))
    for path in ([] if legacy_only else files):
        result = db.execute("""
            SELECT p.md5, p.music, l.curated, coalesce(l.scraped,p.music_style_scraped),
                   l.discogs,l.lastfm,l.tagtraum,coalesce(l.artist,p.artist),coalesce(l.title,p.title)
            FROM read_parquet(?) p LEFT JOIN labels l ON p.md5=l.md5
            WHERE list_contains(p.NOMML_Instrument, 'Bass') AND list_contains(p.NOMML_Instrument, 'Guitar')
            """, [path])
        source = f"v2_{Path(path).parent.name}_{Path(path).stem}"
        while batch := result.fetchmany(512):
            yield source, batch
    files_v1 = sorted(str(p) for p in root.glob("v1.0.0/*.parquet"))
    for path in files_v1:
        result = db.execute("""
            SELECT p.md5,p.music,l.curated,coalesce(l.scraped,cast(p.genres_scraped AS VARCHAR)),
                   l.discogs,l.lastfm,l.tagtraum,coalesce(l.artist,p.artist_scraped),coalesce(l.title,p.title_scraped)
            FROM read_parquet(?) p ANTI JOIN read_parquet(?) v2 ON p.md5=v2.md5
            LEFT JOIN labels l ON p.md5=l.md5
            """, [path, files])
        while batch := result.fetchmany(512):
            yield f"v1_unique_{Path(path).stem}", batch
    result = db.execute("""
        SELECT p.md5,p.music,l.curated,l.scraped,l.discogs,l.lastfm,l.tagtraum,l.artist,l.title
        FROM read_parquet(?) p ANTI JOIN read_parquet(?) v2 ON p.md5=v2.md5
        ANTI JOIN read_parquet(?) v1 ON p.md5=v1.md5 LEFT JOIN labels l ON p.md5=l.md5
        """, [str(root / "no-drums/*.parquet"), files, files_v1])
    while batch := result.fetchmany(512):
        yield "no_drums_unique", batch


def lakh_batches(path):
    with ZipFile(path) as archive:
        batch = []
        for name in sorted(archive.namelist()):
            parts = Path(name).parts
            if not name.lower().endswith((".mid", ".midi")) or len(parts) != 3:
                continue
            artist = parts[1]
            title = re.sub(r"\.\d+$", "", Path(name).stem)
            raw = archive.read(name)
            batch.append((md5(raw).hexdigest(), raw, None, None, None, None, None, artist, title))
            if len(batch) == 512:
                yield "clean_midi", batch
                batch = []
        if batch:
            yield "clean_midi", batch


def prepare(args, pool, hashes, artists):
    identities, signatures = set(), set()
    counts = Counter()
    sources = Counter()
    def restore(receipt, source):
        cached = json.loads(receipt.read_text(encoding="utf-8"))
        for digest, identity, signature in cached["accepted"]:
            hashes.add(digest)
            identities.add(identity)
            signatures.add(signature)
        counts.update(cached["counts"])
        sources[source] += cached["counts"].get("windows", 0)

    def run(batches):
        indices = Counter()
        for source, batch in batches:
            index = indices[source]
            indices[source] += 1
            if source in args.retry_source:
                if index == 0:
                    for receipt in sorted(args.out.glob(f"{source}_[0-9][0-9][0-9][0-9].json")):
                        restore(receipt, source)
                dest = args.out / f"{source}_retry_{index:04d}"
            else:
                dest = args.out / f"{source}_{index:04d}"
            receipt = dest.with_suffix(".json")
            if receipt.exists():
                restore(receipt, source)
                continue
            candidates = []
            batch_counts = Counter(rows=len(batch))
            for digest, raw, curated, scraped, discogs, lastfm, tagtraum, artist, title in batch:
                artist_key = normalized(artist)
                if digest in hashes or (artist_key and artist_key in artists):
                    batch_counts["known_or_held_out"] += 1
                    continue
                style = genre((curated or "").lower(), (scraped or "").lower(),
                              [(value or "").lower() for value in (discogs, lastfm, tagtraum)])
                candidates.append((digest, song(artist_key, normalized(title)), style, raw))
            accepted = []
            arrays = []
            results = pool.map(extract, candidates, chunksize=8) if pool else map(extract, candidates)
            for status, item in results:
                if item is None:
                    batch_counts[status] += 1
                    continue
                digest, identity, signature, style, windows = item
                if digest in hashes or (identity and identity in identities) or signature in signatures:
                    batch_counts["alternate_arrangement"] += 1
                    continue
                hashes.add(digest)
                identities.add(identity)
                signatures.add(signature)
                accepted.append((digest, identity, signature))
                arrays.extend((*window, STYLES[style]) for window in windows)
                batch_counts["usable"] += 1
                batch_counts[f"{style}_windows"] += len(windows)
            if arrays:
                x, chords, groove, style = zip(*arrays)
                temp = dest.with_suffix(".partial.npz")
                np.savez_compressed(temp, x=np.asarray(x, dtype=np.float16),
                                    chord=np.asarray(chords, dtype=np.int8),
                                    groove=np.asarray(groove, dtype=np.int8), style=np.asarray(style, dtype=np.int8))
                temp.replace(dest.with_suffix(".npz"))
            batch_counts["windows"] = len(arrays)
            temp = dest.with_suffix(".partial.json")
            temp.write_text(json.dumps({"accepted": accepted, "counts": batch_counts}), encoding="utf-8")
            temp.replace(receipt)
            counts.update(batch_counts)
            sources[source] += len(arrays)
            if index % 8 == 0:
                print(source, index, dict(counts), flush=True)
        return {"counts": dict(counts), "windows_by_shard_group": dict(sources)}

    if not args.legacy_only:
        run(lakh_batches(args.clean))
    db = duckdb.connect()
    db.execute("SET threads=4")
    db.execute("SET memory_limit='4GB'")
    if args.legacy_only:
        row_counts = Counter()
        for receipt in sorted(args.out.glob("*.json")):
            name = re.fullmatch(r"(clean_midi|v2_\w+?)(?:_retry)?_\d{4}", receipt.stem)
            if name:
                cached = json.loads(receipt.read_text(encoding="utf-8"))
                row_counts[name[1], "_retry_" in receipt.stem] += cached["counts"]["rows"]
                restore(receipt, name[1])
        files = sorted(str(p) for p in args.gigamidi.glob("v2.0.0/*/*.parquet"))
        for path, size in db.execute("""
            SELECT filename,count(*) FROM read_parquet(?, filename=true)
            WHERE list_contains(NOMML_Instrument,'Bass') AND list_contains(NOMML_Instrument,'Guitar')
            GROUP BY filename
            """, [files]).fetchall():
            source = f"v2_{Path(path).parent.name}_{Path(path).stem}"
            if size not in (row_counts[source, False], row_counts[source, True]):
                raise ValueError(f"Incomplete broad preparation for {source}")
        with ZipFile(args.clean) as archive:
            size = sum(n.lower().endswith((".mid", ".midi")) and len(Path(n).parts) == 3 for n in archive.namelist())
        if row_counts["clean_midi", False] != size:
            raise ValueError("Incomplete clean MIDI preparation")
    metadata(db, args.gigamidi)
    summary = run(gigamidi_batches(db, args.gigamidi, legacy_only=args.legacy_only))
    temp = args.out / "summary.partial"
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.out / "summary.json")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gigamidi", type=Path)
    parser.add_argument("clean", type=Path)
    parser.add_argument("reference_manifest", type=Path)
    parser.add_argument("pop_archive", type=Path)
    parser.add_argument("pop_split", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--legacy-only", action="store_true", help="Resume after the clean and V2 groups are complete")
    parser.add_argument("--retry-source", action="append", default=[],
                        help="Re-scan a partially processed group while retaining committed windows")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.reference_manifest.read_text(encoding="utf-8"))
    hashes = {r["md5"] for r in rows}
    artists = {r["artist_group"] for r in rows if r["split"] != 0}
    phrases = {fp for r in rows if r["split"] != 0 for fp in fingerprints(r["lead"])}
    pop = json.loads(args.pop_split.read_text(encoding="utf-8"))
    with ZipFile(args.pop_archive) as archive:
        for name in pop["validation"] + pop["test"]:
            raw = archive.read(name)
            hashes.add(md5(raw).hexdigest())
            parts = read_parts(raw)
            notes = monophonic([n for key, track in parts.items() if key[-1] == "melody" for n in track])
            phrases.update(fingerprints(notes))
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, initializer=load_worker, initargs=(phrases,)) as pool:
            prepare(args, pool, hashes, artists)
    else:
        load_worker(phrases)
        prepare(args, None, hashes, artists)


if __name__ == "__main__":
    main()
