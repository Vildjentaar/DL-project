"""Separated dev comparisons: (1) Arrangement contribution (old A vs old D), (2) Training contribution (old D vs clean D).

Uses only verified motif_dev inputs (never touches v2 eval or calibration songs), loads ONLY the specified
band_planner checkpoints (no character_groove.pt or arrangement_density.pt), preserves identical source,
window, lead, tempo map, and FluidSynth render settings across all conditions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np
from mido import MidiFile, tempo2bpm

import diagnose_listening_pack as dg
import render_listening_pack as rl
import run_arrangement_dev as rad
from prepare_screened_bundle import generated_spec, restore_reference
from songgen.cover import band_cover
from songgen.cover.band_plan import monophonic
from songgen.cover.pilot_data import read_parts

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
BARS = 8
STYLE = "rock"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lead_midi_sig(path: Path):
    mid = MidiFile(path)
    lead = next(t for t in mid.tracks if t.name == "lead")
    return [(m.type, getattr(m, "note", None), getattr(m, "velocity", None), m.time) for m in lead]


def tempo_sig(path: Path):
    mid = MidiFile(path)
    return [(m.type, getattr(m, "tempo", None), getattr(m, "numerator", None), m.time) for m in mid.tracks[0]]


def midi_events(path: Path) -> set[tuple[int, int, str]]:
    notes = dg.parse(path, True)
    return {(n["step"], n["pitch"], n["role"]) for n in notes if n["role"] != "lead"}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def render_pair_and_clips(song_dir: Path, tempo: int, cond_names: list[str]):
    (song_dir / "raw").mkdir(exist_ok=True)
    secs = ceil(BARS * 4 * 60 / tempo + 2)
    n = int(secs * rl.SR)
    raw = {}
    for c in cond_names:
        wav = song_dir / "raw" / f"{c}.raw.wav"
        rl.render(song_dir / f"{c}.mid", wav)
        x = rl.read_wav(wav)
        raw[c] = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
    l = {c: rl.lufs(raw[c]) for c in cond_names}
    pk = {c: float(np.max(np.abs(raw[c]))) for c in cond_names}
    target = float(np.mean(list(l.values())))
    for c in cond_names:
        if pk[c] > 0:
            target = min(target, l[c] + 20 * np.log10(10 ** (-1 / 20) / pk[c]))
    gains = {c: target - l[c] for c in cond_names}
    clips = {}
    for c in cond_names:
        clips[c] = raw[c] * 10 ** (gains[c] / 20)
        rl.write_wav(song_dir / f"{c}.wav", clips[c])

    gap = np.zeros((int(rl.GAP * rl.SR), 2))
    pairs = {
        "compare_arrangement_oldA_vs_oldD.wav": ("old_A", "old_D"),
        "compare_training_oldD_vs_cleanD.wav": ("old_D", "clean_D"),
    }
    timelines = {}
    for fname, order in pairs.items():
        pieces, t, tl = [], 0.0, []
        for c in order:
            tl.append({"condition": c, "start_s": round(t, 3), "end_s": round(t + secs, 3),
                       "music_end_s": round(t + BARS * 4 * 60 / tempo, 3)})
            pieces += [clips[c], gap]
            t += secs + rl.GAP
        rl.write_wav(song_dir / fname, np.concatenate(pieces[:-1]))
        timelines[fname] = tl

    info = {
        "engine": "fluidsynth 2.6.3 (-g 0.6, TimGM6mb.sf2, identical across all conditions)",
        "soundfont": str(rl.SF2),
        "soundfont_sha256": rl.sha(rl.SF2),
        "tempo_bpm": tempo,
        "clip_seconds": secs,
        "target_lufs": target,
        "conditions": {
            c: {"raw_lufs": l[c], "raw_peak_dbfs": 20 * np.log10(max(pk[c], 1e-9)),
                "gain_db": gains[c], "matched_lufs": rl.lufs(clips[c])}
            for c in cond_names
        },
        "comparison_timelines": timelines,
    }
    (song_dir / "render_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old-ckpt", type=Path, default=H / "models/symbolic-cover/band_planner.pt")
    ap.add_argument("--clean-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=H / "outputs/clean_band_v2/dev_comparison")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = rad.verify_dev_sources()

    old_model = band_cover.load_planner(args.old_ckpt)
    clean_model = band_cover.load_planner(args.clean_ckpt)

    cond_specs = [
        ("old_A", old_model, "A"),
        ("old_D", old_model, "D"),
        ("clean_A", clean_model, "A"),
        ("clean_D", clean_model, "D"),
    ]
    cond_names = [c for c, _, _ in cond_specs]

    report = {
        "style": STYLE,
        "bars": BARS,
        "weights_loaded": {
            "old_planner": str(args.old_ckpt.resolve()),
            "old_planner_sha256": sha256_file(args.old_ckpt),
            "clean_planner": str(args.clean_ckpt.resolve()),
            "clean_planner_sha256": sha256_file(args.clean_ckpt),
            "character_groove_loaded": False,
            "arrangement_density_loaded": False,
            "other_neural_weights_loaded": [],
        },
        "songs": {},
    }
    csv_rows = []

    for src in sources:
        slug = src["slug"]
        sdir = out / slug
        sdir.mkdir(parents=True, exist_ok=True)
        parts = read_parts(src["path"].read_bytes())
        lead_key = band_cover.select_lead_key(parts, src.get("lead_track"))
        lead_all = monophonic(parts[lead_key])
        total = ceil(max(p + du for notes in parts.values() for p, _, du in notes) / 16)
        start, _ = rad.choose_window(parts, lead_key, lead_all, total)
        lead_notes = [(p - start * 16, q, min(du, (start + BARS) * 16 - p)) for p, q, du in lead_all
                      if start * 16 <= p < (start + BARS) * 16]
        source_mid = MidiFile(src["path"])
        tempo = next((round(tempo2bpm(m.tempo)) for m in source_mid.merged_track if m.type == "set_tempo"), 120)

        ref_path = sdir / "source_window_reference.mid"
        guitar, _ = restore_reference(src["path"], ref_path, start + 1, BARS)
        case = {"id": slug, "bars": BARS, "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_path), "lead_tracks": [], "riff_tracks": guitar}}
        metas = {}
        for cname, model, mode in cond_specs:
            mpath = sdir / f"{cname}.mid"
            metas[cname] = band_cover.write_source_aware_cover(
                mpath, model, source_mid, parts, lead_key, lead_notes, BARS, tempo, STYLE,
                mode=mode, start_bar=start + 1, use_markers=False,
            )
            case[cname] = generated_spec(mpath)

        # Invariance checks across all 4 conditions
        base_lead = lead_midi_sig(sdir / "old_A.mid")
        base_tempo = tempo_sig(sdir / "old_A.mid")
        lead_ok = all(lead_midi_sig(sdir / f"{c}.mid") == base_lead for c in cond_names)
        tempo_ok = all(tempo_sig(sdir / f"{c}.mid") == base_tempo for c in cond_names)
        assert lead_ok and tempo_ok, f"{slug}: lead or tempo mismatch!"

        metrics, ref_info = rad.score_versions(case, cond_names)
        ev = {c: midi_events(sdir / f"{c}.mid") for c in cond_names}
        similarity = {
            "old_A_vs_old_D_accomp_jaccard": round(jaccard(ev["old_A"], ev["old_D"]), 4),
            "old_D_vs_clean_D_accomp_jaccard": round(jaccard(ev["old_D"], ev["clean_D"]), 4),
            "old_A_vs_clean_A_accomp_jaccard": round(jaccard(ev["old_A"], ev["clean_A"]), 4),
        }
        render_info = render_pair_and_clips(sdir, tempo, cond_names)

        for cname in cond_names:
            ms = rad.midi_summary(sdir / f"{cname}.mid")
            csv_rows.append({
                "song": slug, "condition": cname, **metrics[cname],
                "n_lead": ms["lead"]["n"], "n_guitar": ms["rhythm_guitar"]["n"],
                "n_bass": ms["bass"]["n"], "n_drums": ms["drums"]["n"],
                "guitar_unique_vel": ms["rhythm_guitar"]["unique_velocities"],
            })

        report["songs"][slug] = {
            "artist": src["artist"], "title": src["title"], "group": src["group"],
            "composition_id": src["composition_id"], "window_start_bar_one_based": start + 1,
            "tempo_bpm": tempo,
            "verification": {"lead_identical_all_4": lead_ok, "tempo_map_identical_all_4": tempo_ok},
            "metrics": metrics,
            "accompaniment_similarity": similarity,
            "planner_chords_old": metas["old_A"]["chords"],
            "planner_chords_clean": metas["clean_A"]["chords"],
            "confident_source_chord_slots": metas["old_D"]["confident_source_chord_slots"],
            "render_info": render_info,
        }
        print(slug, "lead_ok=", lead_ok, "tempo_ok=", tempo_ok, "sim=", similarity, flush=True)

    (out / "comparison_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "comparison_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("Wrote", out / "comparison_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
