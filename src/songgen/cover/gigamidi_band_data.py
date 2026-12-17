"""Build an artist-separated, genre-filtered GigaMIDI accompaniment pilot."""

import argparse
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import duckdb
import numpy as np
from mido.midifiles.meta import KeySignatureError

from ..data.drums import gm_to_class
from .band_plan import SLOTS, STEPS, STYLES, melody_features, monophonic, observed_plan
from .pilot_data import choose_roles, read_parts


GENRE = "(^|[^a-z])(rock|metal|grunge|punk)($|[^a-z])"
ROCK = "(^|[^a-z])(rock|grunge|punk)($|[^a-z])"
METAL = "(^|[^a-z])metal($|[^a-z])"
METAL_EXTENDED = "(^|[^a-z])(metal|metalcore|deathcore|grindcore|djent)($|[^a-z])"
WIDTH = SLOTS * STEPS


def select_metadata(db, csv_path, limit, *, extra_metal=0):
    db.execute("""
        CREATE TEMP TABLE labels AS
        WITH parsed AS (
            SELECT lower(md5) AS md5, artist, title,
                regexp_replace(lower(artist), '[^a-z0-9]+', '', 'g') AS artist_key,
                regexp_replace(lower(title), '[^a-z0-9]+', '', 'g') AS title_key,
                lower(coalesce(music_styles_curated, '')) AS curated_text,
                lower(coalesce(music_style_scraped, '')) AS scraped_text,
                [lower(coalesce(music_style_audio_text_Tagtraum, '')),
                 lower(coalesce(music_style_audio_text_Discogs, '')),
                 lower(coalesce(music_style_audio_text_Lastfm, ''))] AS tag_texts,
                regexp_matches(lower(coalesce(music_styles_curated, '')), $2) AS curated,
                regexp_matches(lower(coalesce(music_style_scraped, '')), $2) AS scraped,
                regexp_matches(lower(coalesce(music_style_audio_text_Tagtraum, '')), $2)::INT
                  + regexp_matches(lower(coalesce(music_style_audio_text_Discogs, '')), $2)::INT
                  + regexp_matches(lower(coalesce(music_style_audio_text_Lastfm, '')), $2)::INT AS votes
            FROM read_csv($1, all_varchar=true)
            WHERE regexp_full_match(md5, '[0-9a-fA-F]{32}')
              AND lower(trim(coalesce(artist, ''))) NOT IN ('', 'unknown', 'various artists', 'various', 'none')
              AND trim(coalesce(title, '')) <> ''
              AND starts_with(file_path, './')
              AND "instrument_category: drums-only: 0, all-instruments-with-drums: 1,no-drums: 2" = '1'
        ), ranked AS (
            SELECT *, IF(curated, 3, IF(votes >= 2, 2, 1)) AS tier,
                CASE
                    WHEN curated THEN curated_text
                    WHEN votes >= 2 THEN
                        concat(IF(regexp_matches(tag_texts[1], $4)::INT
                                  + regexp_matches(tag_texts[2], $4)::INT
                                  + regexp_matches(tag_texts[3], $4)::INT >= 2, 'rock ', ''),
                               IF(regexp_matches(tag_texts[1], $5)::INT
                                  + regexp_matches(tag_texts[2], $5)::INT
                                  + regexp_matches(tag_texts[3], $5)::INT >= 2, 'metal', ''))
                    ELSE scraped_text
                END AS style_text
            FROM parsed
            WHERE curated OR votes >= 2 OR scraped
        ), distinct_songs AS (
            SELECT * FROM ranked
            WHERE artist_key <> '' AND title_key <> ''
            QUALIFY row_number() OVER (
                PARTITION BY artist_key, title_key ORDER BY tier DESC, md5
            ) = 1
        )
        SELECT *, true AS drums_observed, CASE
                WHEN regexp_matches(style_text, $4) AND NOT regexp_matches(style_text, $5) THEN 'rock'
                WHEN regexp_matches(style_text, $5) AND NOT regexp_matches(style_text, $4) THEN 'metal'
                ELSE 'unknown'
            END AS style
        FROM distinct_songs
        QUALIFY row_number() OVER (PARTITION BY artist_key ORDER BY tier DESC, md5) <= 20
        ORDER BY tier DESC, md5 LIMIT $3
    """, [str(csv_path), GENRE, limit, ROCK, METAL])
    if extra_metal:
        db.execute("""
            INSERT INTO labels (md5, artist_key, title_key, tier, style, drums_observed)
            WITH parsed AS (
                SELECT lower(md5) AS md5,
                    regexp_replace(lower(artist), '[^a-z0-9]+', '', 'g') AS artist_key,
                    regexp_replace(lower(title), '[^a-z0-9]+', '', 'g') AS title_key,
                    regexp_matches(lower(coalesce(music_styles_curated, '')), $2) AS curated_metal,
                    trim(coalesce(music_styles_curated, '')) <> '' AS has_curated,
                    regexp_matches(lower(coalesce(music_style_scraped, '')), $2) AS scraped_metal,
                    regexp_matches(lower(coalesce(music_style_audio_text_Tagtraum, '')), $2)::INT
                    + regexp_matches(lower(coalesce(music_style_audio_text_Discogs, '')), $2)::INT
                    + regexp_matches(lower(coalesce(music_style_audio_text_Lastfm, '')), $2)::INT AS votes
                FROM read_csv($1, all_varchar=true)
                WHERE regexp_full_match(md5, '[0-9a-fA-F]{32}')
                    AND lower(trim(coalesce(artist, ''))) NOT IN ('', 'unknown', 'various artists', 'various', 'none')
                    AND "instrument_category: drums-only: 0, all-instruments-with-drums: 1,no-drums: 2" = '2'
            ), eligible AS (
                SELECT *, IF(curated_metal, 3, IF(votes >= 2, 2, 1)) AS tier
                FROM parsed p
                WHERE artist_key <> '' AND title_key <> ''
                    AND (curated_metal OR (NOT has_curated AND (votes >= 2 OR scraped_metal)))
                    AND NOT EXISTS (
                        SELECT 1 FROM labels l WHERE l.md5=p.md5
                            OR (l.artist_key=p.artist_key AND l.title_key=p.title_key)
                    )
                QUALIFY row_number() OVER (PARTITION BY artist_key, title_key ORDER BY tier DESC, md5) = 1
            )
            SELECT md5, artist_key, title_key, tier, 'metal', false
            FROM eligible
            QUALIFY row_number() OVER (PARTITION BY artist_key ORDER BY tier DESC, md5) <= 50
            ORDER BY tier DESC, md5 LIMIT $3
        """, [str(csv_path), METAL_EXTENDED, extra_metal])
    return db.sql("SELECT tier, count(*) FROM labels GROUP BY tier ORDER BY tier DESC").fetchall()


def slice_tracks(tracks, start, positions=None):
    parts = {}
    for role, notes in tracks.items():
        if positions is not None:
            index = positions[role]
            notes = notes[bisect_left(index, start):bisect_left(index, start + WIDTH)]
        events = [(pos - start, gm_to_class(pitch) if role == "drums" else pitch,
                   min(duration, start + WIDTH - pos))
                  for pos, pitch, duration in notes if start <= pos < start + WIDTH]
        parts[role] = sorted(events)
    parts["lead"] = monophonic(parts["lead"])
    return parts


def usable_windows(tracks, *, drums_observed=True):
    tracks = {role: sorted(notes) for role, notes in tracks.items()}
    positions = {role: [pos for pos, _, _ in notes] for role, notes in tracks.items()}
    last = max(pos for notes in tracks.values() for pos, _, _ in notes)
    for start in sorted({pos // WIDTH * WIDTH for pos in positions["lead"]}):
        if start > last - WIDTH + STEPS:
            break
        parts = slice_tracks(tracks, start, positions)
        roles = ("bass", "rhythm", "drums") if drums_observed else ("bass", "rhythm")
        if len(parts["lead"]) < 12 or any(len(parts[role]) < 15 for role in roles):
            continue
        chord, groove = observed_plan(parts)
        if not drums_observed:
            groove[:, 2:] = -1
        if np.count_nonzero(chord >= 0) >= 8:
            yield start, parts["lead"], melody_features(parts["lead"]), chord, groove


def split_artist(artist):
    bucket = int.from_bytes(sha256(f"gigamidi-v1:{artist}".encode()).digest()[:4], "big") % 100
    return 0 if bucket < 80 else 1 if bucket < 90 else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--extra-metal", type=int, default=0, help="Add up to this many labelled drumless metal candidates")
    args = parser.parse_args()
    if args.limit <= 0 or args.extra_metal < 0:
        parser.error("--limit must be positive and --extra-metal nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET memory_limit='4GB'")
    files = sorted(str(path) for path in (args.dataset / "v2.0.0").glob("*/*.parquet"))
    csv_path = args.dataset / "Final-Metadata-Extended-GigaMIDI-Dataset-updated.csv"
    if not files or not csv_path.is_file():
        parser.error("Expected v2.0.0 Parquet and the extended metadata CSV")
    print("Metadata candidates by label tier:", select_metadata(db, csv_path, args.limit, extra_metal=args.extra_metal), flush=True)
    rows = db.execute("""
        SELECT l.md5, l.artist_key, l.tier, l.style, l.drums_observed, p.music
        FROM read_parquet(?) p INNER JOIN labels l ON lower(p.md5)=l.md5
        ORDER BY l.md5
    """, [files])
    x, y, grooves, splits, artists, records = [], [], [], [], [], []
    reasons = Counter()
    used = set()
    seen = set()
    while batch := rows.fetchmany(64):
        for md5, artist, tier, style, drums_observed, midi in batch:
            if md5 in seen:
                continue
            seen.add(md5)
            split = split_artist(artist)
            if not drums_observed and split != 0:
                reasons["extra_training_only"] += 1
                continue
            try:
                parts = choose_roles(read_parts(midi), require_drums=drums_observed)
            except (OSError, EOFError, ValueError, IndexError, KeyError, KeySignatureError):
                reasons["parse_error"] += 1
                continue
            if parts is None:
                reasons["meter_or_roles"] += 1
                continue
            windows = list(usable_windows(parts, drums_observed=drums_observed))[:5]
            if not windows:
                reasons["no_usable_window"] += 1
                continue
            used.add(md5)
            for bar, lead, inputs, chord, groove in windows:
                x.append(inputs)
                y.append(chord)
                grooves.append(groove)
                splits.append(split)
                artists.append(artist)
                records.append({"md5": md5, "artist_group": artist, "tier": tier, "style": style,
                                "start_step": bar, "split": split, "lead": lead, "drums_observed": drums_observed})
        if len(seen) % 256 < 64:
            print(f"{len(seen)} files scanned, {len(x)} windows", flush=True)
    if set(splits) != {0, 1, 2}:
        parser.error(f"Not enough files for every split: {Counter(splits)}")
    for split in (0, 1, 2):
        others = {artist for artist, s in zip(artists, splits) if s != split}
        assert not {artist for artist, s in zip(artists, splits) if s == split} & others
    styles = [STYLES[record["style"]] for record in records]
    np.savez_compressed(args.out / "band_data.npz", x=x, chord=y, groove=grooves, split=splits, style=styles)
    (args.out / "windows.json").write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
    summary = {"audited_files": len(seen), "usable_files": len(used),
               "windows": dict(Counter(splits)), "rejected": dict(reasons),
               "windows_by_style": dict(Counter(record["style"] for record in records)),
               "drumless_metal_training_windows": sum(not record["drums_observed"] for record in records),
               "artists": {split: len({a for a, s in zip(artists, splits) if s == split}) for split in (0, 1, 2)},
               "usable_files_by_label_tier": dict(Counter(tier for _, tier in {(r["md5"], r["tier"]) for r in records}))}
    (args.out / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
