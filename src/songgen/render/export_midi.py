"""Standard MIDI Exporter for REMI tokens (separated per instrument).

Converts REMI token sequences into standard Type 0 and Type 1 .mid files compatible
with major DAWs (Ableton, FL Studio, Logic, Reaper, Cubase) and VST instruments
(EZdrummer, Superior Drummer, Kontakt, Modo Bass, Neural DSP, Ample Guitar, etc.).

Features:
- Separate standard .mid files for each instrument (drums, bass, rhythm guitar, lead guitar).
- Optional multi-track .mid file containing all instruments aligned to the same tempo and grid.
- Proper GM drum mapping (Channel 10, standard GM pitch numbers).
- Natural velocity stratification for realistic VST multi-sample triggering.
- Optional key transposition back to original song key.
- CLI to export chunks from the token store or from arbitrary token lists / JSON files.

Usage CLI:
  # Export 5 random snippets from validation set:
  python -m songgen.render.export_midi --sample-n 5 --split val --out exports/

  # Export a specific song chunk:
  python -m songgen.render.export_midi --song "311/Down.mid" --chunk 1 --out exports/

  # Export with transposition back to original song key:
  python -m songgen.render.export_midi --song "311/Down.mid" --chunk 1 --original-key --out exports/
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pretty_midi

from ..data.drums import class_to_gm
from ..tokens import vocab as V
from ..tokens.encode import Event, decode_bars

# GM Program definitions and display names
ROLE_INFO = {
    "drums": {"program": 0, "is_drum": True, "name": "Drums", "channel": 9},
    "bass": {"program": 33, "is_drum": False, "name": "Bass (Finger)", "channel": 0},
    "rhythm": {"program": 29, "is_drum": False, "name": "Rhythm Guitar", "channel": 1},
    "lead": {"program": 30, "is_drum": False, "name": "Lead Guitar", "channel": 2},
}

# Dynamic velocities per drum class for multi-sampled VST drum instruments
DRUM_CLASS_VELOCITIES = {
    0: 105,  # Kick
    1: 100,  # Snare
    2: 85,   # Side stick / clap
    3: 88,   # Closed hat
    4: 92,   # Open hat
    5: 78,   # Pedal hat
    6: 95,   # Low tom
    7: 95,   # Mid tom
    8: 98,   # High tom
    9: 102,  # Crash
    10: 90,  # Ride
    11: 82,  # Other percussion
}

DEFAULT_VELOCITIES = {
    "drums": 95,
    "bass": 92,
    "rhythm": 90,
    "lead": 98,
}


def clean_tokens(tokens: Union[List[int], np.ndarray]) -> List[int]:
    """Extract target BAR tokens if tokens sequence contains conditioning or special tokens."""
    toks = [int(t) for t in tokens]
    if V.TGT in toks:
        idx = toks.index(V.TGT)
        toks = toks[idx + 1:]
    if V.EOS in toks:
        toks = toks[:toks.index(V.EOS)]
    return toks


def events_to_midi(
    role: str,
    events: List[Event],
    tempo: float = 120.0,
    transpose: int = 0,
) -> pretty_midi.PrettyMIDI:
    """Convert REMI Event list into a standard single-instrument PrettyMIDI object."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    info = ROLE_INFO.get(role, {"program": 0, "is_drum": False, "name": role, "channel": 0})
    is_drum = info["is_drum"]

    inst = pretty_midi.Instrument(
        program=info["program"],
        is_drum=is_drum,
        name=info["name"],
    )

    sec_per_16th = (60.0 / tempo) / 4.0

    for e in events:
        start_sec = (e.bar * 16 + e.pos) * sec_per_16th

        if is_drum:
            pitch = class_to_gm(e.value)
            # Drums: give a crisp 1/16th note length so notes display as readable blocks in DAWs
            end_sec = start_sec + min(sec_per_16th * 0.9, 0.15)
            vel = DRUM_CLASS_VELOCITIES.get(int(e.value), DEFAULT_VELOCITIES["drums"])
        else:
            raw_pitch = int(e.value) + transpose
            pitch = int(np.clip(raw_pitch, 0, 127))
            duration_16ths = max(int(e.dur), 1)
            end_sec = start_sec + duration_16ths * sec_per_16th
            vel = DEFAULT_VELOCITIES.get(role, 90)

        note = pretty_midi.Note(
            velocity=vel,
            pitch=pitch,
            start=start_sec,
            end=end_sec,
        )
        inst.notes.append(note)

    pm.instruments.append(inst)
    return pm


def create_multitrack_midi(
    role_events: Dict[str, List[Event]],
    tempo: float = 120.0,
    transpose: int = 0,
) -> pretty_midi.PrettyMIDI:
    """Combine events for multiple roles into one multi-track PrettyMIDI object."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    sec_per_16th = (60.0 / tempo) / 4.0

    # Order instruments logically: drums, bass, rhythm, lead
    for role in V.ROLES:
        if role not in role_events or not role_events[role]:
            continue

        events = role_events[role]
        info = ROLE_INFO.get(role, {"program": 0, "is_drum": False, "name": role, "channel": 0})
        is_drum = info["is_drum"]

        inst = pretty_midi.Instrument(
            program=info["program"],
            is_drum=is_drum,
            name=info["name"],
        )

        for e in events:
            start_sec = (e.bar * 16 + e.pos) * sec_per_16th
            if is_drum:
                pitch = class_to_gm(e.value)
                end_sec = start_sec + min(sec_per_16th * 0.9, 0.15)
                vel = DRUM_CLASS_VELOCITIES.get(int(e.value), DEFAULT_VELOCITIES["drums"])
            else:
                raw_pitch = int(e.value) + transpose
                pitch = int(np.clip(raw_pitch, 0, 127))
                duration_16ths = max(int(e.dur), 1)
                end_sec = start_sec + duration_16ths * sec_per_16th
                vel = DEFAULT_VELOCITIES.get(role, 90)

            inst.notes.append(pretty_midi.Note(
                velocity=vel,
                pitch=pitch,
                start=start_sec,
                end=end_sec,
            ))

        pm.instruments.append(inst)

    return pm


def export_role_tokens_to_midi(
    role: str,
    tokens: Union[List[int], np.ndarray],
    out_path: Union[str, Path],
    tempo: float = 120.0,
    transpose: int = 0,
) -> Optional[Path]:
    """Decode a single role's token sequence and save as a standard .mid file."""
    toks = clean_tokens(tokens)
    if not toks:
        return None

    try:
        events, n_bars = decode_bars(role, toks)
    except Exception as exc:
        raise ValueError(f"Failed to decode {role} tokens: {exc}") from exc

    if not events:
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm = events_to_midi(role, events, tempo=tempo, transpose=transpose)
    pm.write(str(out_path))
    return out_path


def export_multitrack_tokens(
    role_tokens: Dict[str, Union[List[int], np.ndarray]],
    out_dir: Union[str, Path],
    prefix: str = "snippet",
    tempo: float = 120.0,
    transpose: int = 0,
    export_combined: bool = True,
) -> Dict[str, Path]:
    """Export separate .mid files for each role, plus an optional combined multi-track .mid."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoded_events: Dict[str, List[Event]] = {}
    written_files: Dict[str, Path] = {}

    for role, toks in role_tokens.items():
        cleaned = clean_tokens(toks)
        if not cleaned:
            continue
        try:
            evs, _ = decode_bars(role, cleaned)
            if evs:
                decoded_events[role] = evs
                file_path = out_dir / f"{prefix}_{role}.mid"
                pm = events_to_midi(role, evs, tempo=tempo, transpose=transpose)
                pm.write(str(file_path))
                written_files[role] = file_path
        except Exception as exc:
            print(f"Warning: could not decode role '{role}': {exc}")

    if export_combined and len(decoded_events) > 0:
        combined_path = out_dir / f"{prefix}_multitrack.mid"
        pm_combined = create_multitrack_midi(decoded_events, tempo=tempo, transpose=transpose)
        pm_combined.write(str(combined_path))
        written_files["multitrack"] = combined_path

    return written_files


def export_chunk_from_store(
    tokens_dir: Union[str, Path],
    song_id: str,
    chunk_idx: int,
    out_dir: Union[str, Path],
    parquet_dir: Union[str, Path] = Path("data/parquet"),
    transpose_to_original: bool = False,
    override_tempo: Optional[float] = None,
) -> Dict[str, Path]:
    """Read tokens for a specific chunk from the token store and export separate .mid files."""
    import pandas as pd

    tokens_dir = Path(tokens_dir)
    parquet_dir = Path(parquet_dir)
    out_dir = Path(out_dir)

    bars = np.memmap(tokens_dir / "bars.bin", dtype=np.uint16, mode="r")
    roles = pd.read_parquet(tokens_dir / "roles_tok.parquet")
    chunks = pd.read_parquet(tokens_dir / "chunks_tok.parquet")

    chunk_rows = chunks[(chunks.song_id == song_id) & (chunks.chunk_idx == chunk_idx)]
    if chunk_rows.empty:
        raise ValueError(f"Chunk not found: song_id={song_id}, chunk_idx={chunk_idx}")
    chunk_meta = chunk_rows.iloc[0].to_dict()

    role_rows = roles[(roles.song_id == song_id) & (roles.chunk_idx == chunk_idx)]
    if role_rows.empty:
        raise ValueError(f"No role tokens found for song_id={song_id}, chunk_idx={chunk_idx}")

    # Determine tempo
    tempo = override_tempo
    if tempo is None:
        songs_p = parquet_dir / "songs.parquet"
        if songs_p.exists():
            songs_df = pd.read_parquet(songs_p).set_index("song_id")
            if song_id in songs_df.index and not pd.isna(songs_df.loc[song_id, "tempo_mean"]):
                tempo = float(songs_df.loc[song_id, "tempo_mean"])
    if tempo is None:
        tb = chunk_meta.get("tempo_bucket", 2)
        tempo = [70.0, 90.0, 110.0, 130.0, 150.0][int(tb)]

    # Determine transposition
    transpose = 0
    if transpose_to_original:
        keys_p = parquet_dir / "keys.parquet"
        if keys_p.exists():
            keys_df = pd.read_parquet(keys_p).set_index("song_id")
            if song_id in keys_df.index:
                shift = int(keys_df.loc[song_id, "shift"])
                transpose = -shift

    # Load tokens per role
    role_tokens: Dict[str, np.ndarray] = {}
    for r in role_rows.itertuples():
        role_tokens[r.role] = np.asarray(bars[r.offset: r.offset + r.length])

    clean_song_slug = re.sub(r"[^\w\-]", "_", song_id.replace(".mid", "").replace("/", "__"))
    prefix = f"{clean_song_slug}_chunk{chunk_idx:02d}_{chunk_meta.get('label', 'sec')}"
    target_dir = out_dir / prefix

    written = export_multitrack_tokens(
        role_tokens=role_tokens,
        out_dir=target_dir,
        prefix=prefix,
        tempo=tempo,
        transpose=transpose,
        export_combined=True,
    )

    # Write human-readable metadata sidecar
    summary = {
        "song_id": song_id,
        "chunk_idx": int(chunk_idx),
        "label": chunk_meta.get("label"),
        "n_bars": int(chunk_meta.get("n_bars", 0)),
        "tempo_bpm": round(float(tempo), 2),
        "key_mode": chunk_meta.get("mode"),
        "transposition_semitones": int(transpose),
        "roles_exported": list(role_tokens.keys()),
        "files": {k: str(v.name) for k, v in written.items()},
    }
    (target_dir / "meta.json").write_text(json.dumps(summary, indent=2))
    return written


def main():
    ap = argparse.ArgumentParser(description="Export REMI tokens to standard separated .mid files for VST audition.")
    ap.add_argument("--tokens-dir", type=Path, default=Path("data/tokens_guitar"),
                    help="Token store directory (data/tokens_guitar or data/tokens)")
    ap.add_argument("--parquet-dir", type=Path, default=Path("data/parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/exports_midi"),
                    help="Directory to write exported .mid files to")
    ap.add_argument("--song", type=str, default=None, help="Song ID (relative path in data/)")
    ap.add_argument("--chunk", type=int, default=0, help="Chunk index within the song")
    ap.add_argument("--sample-n", type=int, default=None,
                    help="Sample N random chunks across the dataset to export")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"],
                    help="Dataset split when sampling chunks")
    ap.add_argument("--original-key", action="store_true",
                    help="Transpose back to song's original recorded key")
    ap.add_argument("--tempo", type=float, default=None, help="Force specific tempo (BPM)")
    ap.add_argument("--token-file", type=Path, default=None,
                    help="Path to JSON or text file containing token IDs to export")
    ap.add_argument("--role", type=str, default="drums",
                    choices=["drums", "bass", "rhythm", "lead"],
                    help="Role name if exporting raw tokens from --token-file")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Direct file export
    if args.token_file:
        raw = json.loads(args.token_file.read_text()) if args.token_file.suffix == ".json" else [
            int(x) for x in args.token_file.read_text().split()
        ]
        out_f = args.out / f"{args.token_file.stem}_{args.role}.mid"
        tempo = args.tempo or 120.0
        res = export_role_tokens_to_midi(args.role, raw, out_f, tempo=tempo)
        if res:
            print(f"Exported: {res}")
        return

    # 2. Specific song + chunk
    if args.song:
        written = export_chunk_from_store(
            tokens_dir=args.tokens_dir,
            song_id=args.song,
            chunk_idx=args.chunk,
            out_dir=args.out,
            parquet_dir=args.parquet_dir,
            transpose_to_original=args.original_key,
            override_tempo=args.tempo,
        )
        print(f"Exported chunk {args.chunk} of '{args.song}':")
        for role, p in written.items():
            print(f"  [{role:>10}] -> {p}")
        return

    # 3. Sample N chunks from dataset
    n_samples = args.sample_n if args.sample_n is not None else 3
    import pandas as pd

    chunks = pd.read_parquet(args.tokens_dir / "chunks_tok.parquet")
    roles = pd.read_parquet(args.tokens_dir / "roles_tok.parquet")

    # Pick songs that have both rhythm and lead guitar if available
    sub_chunks = chunks[chunks.split == args.split]
    role_counts = roles.groupby(["song_id", "chunk_idx"]).role.nunique().rename("n_roles")
    merged = sub_chunks.merge(role_counts, on=["song_id", "chunk_idx"], how="inner")
    # prioritize chunks with maximum instruments present
    merged = merged.sort_values("n_roles", ascending=False)
    sample_pool = merged[merged.n_roles >= 3]
    if sample_pool.empty:
        sample_pool = merged

    sampled = sample_pool.sample(min(n_samples, len(sample_pool)), random_state=42)

    print(f"Exporting {len(sampled)} multi-instrument snippets ({args.split} split) to {args.out} ...")
    for row in sampled.itertuples():
        written = export_chunk_from_store(
            tokens_dir=args.tokens_dir,
            song_id=row.song_id,
            chunk_idx=int(row.chunk_idx),
            out_dir=args.out,
            parquet_dir=args.parquet_dir,
            transpose_to_original=args.original_key,
            override_tempo=args.tempo,
        )
        prefix = f"{row.song_id} (chunk {row.chunk_idx}, {row.label})"
        print(f"\nSnippet: {prefix}")
        for r, p in written.items():
            print(f"  -> {p.name}")

    print(f"\nFinished. All files written to: {args.out}")


if __name__ == "__main__":
    main()
