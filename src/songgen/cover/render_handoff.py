"""Export a renderer-neutral cover project from the frozen symbolic pipeline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from mido import MetaMessage, MidiFile, MidiTrack

ROLES = ("lead", "rhythm", "bass", "drums", "harmony_color", "guitar_feature")
GLOBAL_EVENTS = {"set_tempo", "time_signature", "key_signature"}


def select_events(track, types, keep):
    """Filter MIDI events while preserving absolute event times."""
    selected = MidiTrack()
    pending = 0
    for message in track:
        pending += message.time
        if (message.type in types) == keep:
            selected.append(message.copy(time=pending))
            pending = 0
    return selected


def export_role_midis(source_path, out):
    source = MidiFile(source_path)
    conductor = select_events(source.merged_track, GLOBAL_EVENTS, keep=True)
    duration_ticks = sum(message.time for message in source.merged_track)
    tracks_by_role = {role: [] for role in ROLES}
    for track in source.tracks:
        if not any(msg.type == "note_on" and msg.velocity for msg in track):
            continue
        if track.name not in tracks_by_role:
            raise ValueError(f"Unrecognized musical track: {track.name!r}")
        tracks_by_role[track.name].append(track)

    if not tracks_by_role["lead"]:
        raise ValueError("Cover MIDI has no lead notes")
    roles = {}
    (out / "parts").mkdir()
    for role, source_tracks in tracks_by_role.items():
        if not source_tracks:
            continue
        part = MidiFile(type=1, ticks_per_beat=source.ticks_per_beat)
        part.tracks.append(conductor.copy())
        for track in source_tracks:
            events = select_events(track, GLOBAL_EVENTS | {"end_of_track"}, keep=False)
            tail = duration_ticks - sum(message.time for message in events)
            events.append(MetaMessage("end_of_track", time=tail))
            part.tracks.append(events)
        relative = f"parts/{role}.mid"
        part.save(out / relative)
        roles[role] = relative
    return roles, source.ticks_per_beat, duration_ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path, help="New or empty output directory")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--style", choices=("metal", "rock"), default="metal")
    parser.add_argument("--lead-track", type=int, help="Select a zero-based MIDI track")
    parser.add_argument("--lead-harmony-checkpoint", type=Path, help="Optional melody-only estimator")
    parser.add_argument("--metal-gtx", action="store_true", help="Export optional guitar keyswitch MIDI")
    for name in ("pitch-model", "separator-model", "beat-model", "beat-guide", "lead-stem", "cache-dir"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    is_midi = args.input.suffix.lower() in {".mid", ".midi"}
    if not is_midi and args.pitch_model is None:
        parser.error("Audio input requires --pitch-model with a local Basic Pitch ONNX file")
    if not is_midi and args.lead_track is not None:
        parser.error("--lead-track applies to MIDI input")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose a new or empty output directory")

    command = [
        sys.executable, "-m", "songgen.cover.cover_song", str(args.input),
        str(args.models / "band_planner_v2b_s202.pt"), "-", str(args.out),
        "--style", args.style, "--arrangement-mode", "E", "--full-song",
        "--add-solo", "--solo-mode", "melodic_v2", "--guitar-articulation", "tab_pick_v1",
        "--section-energy-mode", "role_guided_v3", "--harmony-color-mode", "color_layer_v1",
        "--velocity-model-checkpoint", str(args.models / "role_velocity_v4_modular_s42.pt"),
        "--busy-lead-velocity-cap", "--riff-cell-ranker-scope", "off", "--midi-only",
    ]
    if args.metal_gtx:
        command.append("--export-metal-gtx")
    if not is_midi:
        command.extend(["--chord-mode", "bass_only", "--export-aligned-lead"])
        if args.separator_model and not args.lead_stem:
            command.extend(["--lead", "vocals"])
    for name in ("lead_track", "lead_harmony_checkpoint", "pitch_model", "separator_model",
                 "beat_model", "beat_guide", "lead_stem", "cache_dir"):
        value = getattr(args, name)
        if value is not None:
            command.extend([f"--{name.replace('_', '-')}", str(value)])
    subprocess.run(command, check=True)

    roles, ticks_per_beat, end_tick = export_role_midis(args.out / "cover.mid", args.out)
    report = json.loads((args.out / "cover.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1,
        "style": args.style,
        "input_kind": "midi" if is_midi else "audio",
        "arrangement": "cover.mid",
        "roles": roles,
        "metadata": "cover.json",
        "bars": report["bars"],
        "ticks_per_beat": ticks_per_beat,
        "end_tick": end_tick,
        "time_origin": "All exported tracks start at the cover MIDI origin",
        "transcription": "transcription.mid" if not is_midi else None,
        "aligned_vocal_or_lead": "aligned_lead.wav" if (args.out / "aligned_lead.wav").is_file() else None,
        "metal_gtx_rhythm": "cover_metal_gtx_rhythm.mid" if args.metal_gtx else None,
        "checkpoint_sha256": {
            name: info["sha256"] for name, info in report["weights_loaded"].items() if info
        },
    }
    (args.out / "render_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
