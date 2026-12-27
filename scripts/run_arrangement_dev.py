"""Four-version arrangement study (A control, B source harmony, C source activity/accents, D = B + C).

Development inputs only: verified motif_dev sources that are neither held-out groups (or their alternates)
nor calibration pieces. The 70 screened evaluation groups are never opened.
"""
import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from mido import MidiFile, tempo2bpm

import diagnose_listening_pack as dg
import render_listening_pack as rl
from prepare_screened_bundle import generated_spec, restore_reference
from score_screened_midi import event_f1, load_condition, quality, ratio, riff_consistency
from songgen.cover import source_aware as sa
from songgen.cover.band_cover import arrange, load_planner, plan, select_lead_key
from songgen.cover.band_plan import monophonic
from songgen.cover.character import source_harmony
from songgen.cover.pilot_data import read_parts
from songgen.cover.prototype import PROGRAMS, write_midi

P = Path(r"C:\Users\Yusuf\Desktop\Deep Learning\Project")
H = P / "DL-project-handoff"
PKG = P / "screened_eval_handoff/screened_eval_handoff"
OUT = H / "outputs/arrangement_dev"
HELD_OUT = {"motif_eval", "cover_eval_target", "cover_eval_non_target", "excluded_overlap"}
BARS = 8
VERSIONS = ("A", "B", "C", "D")
SONGS = [
    {"slug": "hall_oates_kiss_on_my_list", "composition_id": "starock:Hall_and_Oates/Kiss_On_My_List.1.mid"},
    {"slug": "buddy_holly_thatll_be_the_day", "composition_id": "starock:Buddy_Holly/Thatll_Be_The_Day.2.mid"},
    {"slug": "heart_straight_on", "composition_id": "starock:Heart/Straight_On.mid"},
    {"slug": "chumbawamba_tubthumping", "composition_id": "starock:Chumbawamba/Tubthumping.mid", "lead_track": 6},
]
STYLE = "rock"


def verify_dev_sources():
    splits = pd.read_parquet(PKG / "data/unified-v1.splits.v2.parquet")
    songs = pd.read_parquet(PKG / "data/unified-v1.songs.parquet").set_index("composition_id")
    calib = pd.read_csv(PKG / "calibration/calibration_manifest.csv")
    held = set(splits[splits.split.isin(HELD_OUT)].group_key_v2)
    calib_groups = set(splits[splits.composition_id.isin(set(calib.composition_id))].group_key_v2)
    screened70 = set(pd.read_csv(PKG / "run_manifest.csv").group_key_v2)
    rows = splits.set_index("composition_id")
    out = []
    for spec in SONGS:
        cid = spec["composition_id"]
        row, song = rows.loc[cid], songs.loc[cid]
        path = P / "data" / str(song["local_path"]).replace("\\", "/")
        data = path.read_bytes()
        checks = {"split_is_motif_dev": row["split"] == "motif_dev",
                  "group_not_held_out": row["group_key_v2"] not in held,
                  "group_not_calibration": row["group_key_v2"] not in calib_groups,
                  "group_not_in_screened_70": row["group_key_v2"] not in screened70,
                  "sha256_matches_manifest": hashlib.sha256(data).hexdigest() == song["sha256"]}
        if not all(checks.values()):
            raise SystemExit(f"{cid}: failed {checks}")
        out.append({**spec, "path": path, "group": row["group_key_v2"], "artist": song["artist"],
                    "title": song["title"], "checks": checks, "sha256": song["sha256"]})
    return out


def choose_window(parts, lead_key, lead_notes, total_bars):
    best, table = None, []
    for start in range(0, max(1, total_bars - BARS + 1), 4):
        wp = sa.slice_parts(parts, start, BARS)
        lead = [(p - start * 16, q, d) for p, q, d in lead_notes if start * 16 <= p < (start + BARS) * 16]
        coverage = float(sa.lead_activity(lead, BARS).mean())
        counts = sa.bar_activity(wp, lead_key, BARS)
        ratio_ = float((counts.max() - counts.min()) / counts.max()) if counts.max() else 0
        score = coverage + ratio_ if coverage >= 0.75 and counts.min() > 0 else -1
        table.append({"start_bar_zero_based": start, "lead_coverage": round(coverage, 2),
                      "activity_range_ratio": round(ratio_, 2), "score": round(score, 3)})
        if best is None or score > best[0]:
            best = (score, start)
    return best[1], table


def score_versions(case, names):
    root = Path("/")
    ref = load_condition(root, case["reference"], BARS)
    explicit = ref[0]
    gold = explicit
    root_slots = sum(c is not None for c in gold)
    q_slots = sum(c is not None and quality(c) is not None for c in gold)
    res = {}
    for name in names:
        chords, _, activity, accents, riff = load_condition(root, case[name], BARS)
        agree = [(a, b) for a, b in zip(gold, chords) if a is not None and b is not None]
        rh = sum(a.root == b.root for a, b in agree)
        qh = sum(a.root == b.root and quality(a) is not None and quality(a) == quality(b) for a, b in agree)
        corr = float(np.corrcoef(ref[2], activity)[0, 1]) if ref[2].std() > 0 and activity.std() > 0 else None
        res[name] = {"root_accuracy": ratio(rh, root_slots), "root_and_major_minor_accuracy": ratio(qh, q_slots),
                     "bar_activity_correlation": corr, "accent_f1": event_f1(ref[3], accents),
                     "accent_events": len(accents), "riff_repeat_f1": riff_consistency(riff, case["motif_spans"])["mean_f1"]}
    return res, {"root_slots": root_slots, "major_minor_slots": q_slots, "reference_accent_events": len(ref[3]),
                 "reference_bar_activity": ref[2].tolist(), "reference_roots": [None if c is None else c.root for c in gold]}


def midi_summary(path):
    notes = dg.parse(path, True)
    out = {}
    for role in ("lead", "rhythm_guitar", "bass", "drums"):
        key = "guitar" if role == "rhythm_guitar" else role
        sel = [n for n in notes if n["role"] == key]
        out[role] = {"n": len(sel), "unique_velocities": len({n["vel"] for n in sel}),
                     "vel_std": round(float(np.std([n["vel"] for n in sel])), 2) if sel else None}
    return out


def tempo_map(path):
    mid = MidiFile(path)
    return [(m.type, getattr(m, "tempo", None), getattr(m, "numerator", None)) for m in mid.tracks[0]
            if m.type in ("set_tempo", "time_signature")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = verify_dev_sources()
    checkpoint = H / "models/symbolic-cover/band_planner.pt"
    model = load_planner(checkpoint)
    summary = {"branch": "dev/source-aware-arrangement", "style": STYLE, "planner_checkpoint": str(checkpoint),
               "planner_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "songs": {}}
    bar_rows, metric_rows = [], []
    for src in sources:
        slug, d = src["slug"], OUT / src["slug"]
        d.mkdir(parents=True, exist_ok=True)
        data = src["path"].read_bytes()
        parts = read_parts(data)
        lead_key = select_lead_key(parts, src.get("lead_track"))
        lead_all = monophonic(parts[lead_key])
        total = ceil(max(p + du for notes in parts.values() for p, _, du in notes) / 16)
        start, windows = choose_window(parts, lead_key, lead_all, total)
        wp = sa.slice_parts(parts, start, BARS)
        lead_notes = [(p - start * 16, q, min(du, (start + BARS) * 16 - p)) for p, q, du in lead_all
                      if start * 16 <= p < (start + BARS) * 16]
        source = MidiFile(src["path"])
        tempos = sorted({round(tempo2bpm(m.tempo)) for m in source.merged_track if m.type == "set_tempo"})
        tempo = next((round(tempo2bpm(m.tempo)) for m in source.merged_track if m.type == "set_tempo"), 120)
        harmony, groove = plan(model, lead_notes, BARS, STYLE)
        roles = arrange(lead_notes, harmony, groove, STYLE, thresholds=model.groove_thresholds)
        a_notes = sa.to_notes(roles)
        chords = source_harmony(None, wp, lead_key, BARS * 2, use_markers=False)
        counts = sa.bar_activity(wp, lead_key, BARS)
        levels, flat = sa.activity_levels(counts)
        lead_bars = sa.lead_activity(lead_notes, BARS)
        versions, edits = sa.build_versions(a_notes, chords, levels, flat, lead_bars, STYLE, BARS)
        programs = {**PROGRAMS, "rhythm": 30 if STYLE == "metal" else 29}
        paths = {}
        for v, notes in versions.items():
            paths[v] = d / f"{v}.mid"
            sa.write_notes_midi(paths[v], notes, tempo, bars=BARS, programs=programs)
        # regression: A through the new writer equals the existing writer's output
        legacy = d / "_A_legacy_writer.mid"
        write_midi(legacy, roles, tempo, bars=BARS, programs=programs)
        a_identical = legacy.read_bytes() == paths["A"].read_bytes()
        legacy.unlink()
        ref_path = d / "source_window_reference.mid"
        guitar, channels = restore_reference(src["path"], ref_path, start + 1, BARS)
        case = {"id": slug, "bars": BARS, "motif_spans": [[0, 16], [64, 80]],
                "reference": {"midi": str(ref_path), "lead_tracks": [], "riff_tracks": guitar}}
        for v in VERSIONS:
            case[v] = generated_spec(paths[v])
        metrics, ref_info = score_versions(case, VERSIONS)
        # verification of lead and tempo map
        lead_equal = all(sa.lead_signature(versions[v]) == sa.lead_signature(versions["A"]) for v in VERSIONS)
        lead_midi = {v: dg.parse(paths[v], True) for v in VERSIONS}
        lead_midi_equal = all(sorted((n["step"], n["pitch"], n["vel"]) for n in lead_midi[v] if n["role"] == "lead") ==
                              sorted((n["step"], n["pitch"], n["vel"]) for n in lead_midi["A"] if n["role"] == "lead")
                              for v in VERSIONS)
        tempo_equal = all(tempo_map(paths[v]) == tempo_map(paths["A"]) for v in VERSIONS)
        verification = {"lead_notes_identical_in_objects": lead_equal, "lead_notes_identical_in_midi": lead_midi_equal,
                        "tempo_and_meter_identical": tempo_equal, "A_byte_identical_to_existing_writer": a_identical,
                        "source_tempos_in_file_bpm": tempos, "written_tempo_bpm": tempo,
                        "tempo_changes_in_source_file": len(tempos) > 1}
        # per bar differences
        chord_roots = {}
        for v in VERSIONS:
            ch = load_condition(Path("/"), case[v], BARS)[0]
            chord_roots[v] = [None if c is None else c.root for c in ch]
        parsed = {v: dg.parse(paths[v], True) for v in VERSIONS}
        for v in VERSIONS:
            bpc, _ = dg.bass_pcs(parsed[v])
            for b in range(BARS):
                row = {"song": slug, "bar": b + 1, "version": v, "tier": edits["tiers"][b], "source_activity": counts[b],
                       "source_level": round(float(levels[b]), 2), "lead_active": bool(lead_bars[b]),
                       "root_h1": chord_roots[v][2 * b], "root_h2": chord_roots[v][2 * b + 1],
                       "source_root_h1": ref_info["reference_roots"][2 * b], "source_root_h2": ref_info["reference_roots"][2 * b + 1],
                       "source_chord_confident": chords[2 * b] is not None or chords[2 * b + 1] is not None, "bass_pc": bpc[b]}
                for role, key in (("guitar", "guitar"), ("bass", "bass"), ("drums", "drums")):
                    sel = [n for n in parsed[v] if n["role"] == key and n["bar"] == b]
                    row[f"{role}_notes"] = len(sel)
                    row[f"{role}_vel_mean"] = round(float(np.mean([n["vel"] for n in sel])), 1) if sel else ""
                base = {x["bar"]: x for x in bar_rows if x["song"] == slug and x["version"] == "A"}
                if v != "A":
                    a = base[b + 1]
                    row["roots_differ_from_A"] = (row["root_h1"], row["root_h2"]) != (a["root_h1"], a["root_h2"])
                    row["bass_pc_differs_from_A"] = row["bass_pc"] != a["bass_pc"]
                    row["note_count_delta_vs_A"] = sum(row[f"{r}_notes"] for r in ("guitar", "bass", "drums")) - sum(a[f"{r}_notes"] for r in ("guitar", "bass", "drums"))
                bar_rows.append(row)
        for v in VERSIONS:
            metric_rows.append({"song": slug, "version": v, **metrics[v], **{f"n_{k}": x["n"] for k, x in midi_summary(paths[v]).items()},
                                "guitar_unique_velocities": midi_summary(paths[v])["rhythm_guitar"]["unique_velocities"],
                                "guitar_vel_std": midi_summary(paths[v])["rhythm_guitar"]["vel_std"]})
        summary["songs"][slug] = {"artist": src["artist"], "title": src["title"], "group": src["group"], "composition_id": src["composition_id"],
                                  "source_path": str(src["path"]), "source_sha256": src["sha256"], "source_checks": src["checks"],
                                  "lead_track": [lead_key[0], lead_key[1], lead_key[2], lead_key[3]],
                                  "window_start_bar_one_based": start + 1, "window_candidates": windows,
                                  "confident_half_bars": sum(c is not None for c in chords), "half_bars": len(chords),
                                  "source_bar_activity": counts.tolist(), "source_activity_flat": flat,
                                  "verification": verification, "edits": edits, "metrics": metrics, "reference_info": ref_info,
                                  "midi": {v: str(paths[v]) for v in VERSIONS}}
        print(slug, "window", start + 1, "confident", sum(c is not None for c in chords), "/16", "flat" if flat else "", verification)
    (OUT / "dev_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, rows in (("per_bar_differences.csv", bar_rows), ("version_metrics.csv", metric_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
            keys = list({k: 0 for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if not args.skip_render:
        render_all(summary)


def render_all(summary):
    manifest = {"engine": "fluidsynth 2.6.3, identical settings for all versions (-g 0.6)", "soundfont": str(rl.SF2),
                "soundfont_sha256": rl.sha(rl.SF2), "songs": {}}
    for slug, s in summary["songs"].items():
        d = OUT / slug; (d / "raw").mkdir(exist_ok=True)
        tempo = None
        raw, secs = {}, None
        tempo = summary["songs"][slug]["verification"]["written_tempo_bpm"]
        secs = ceil(BARS * 4 * 60 / tempo + 2)
        n = int(secs * rl.SR)
        for v in VERSIONS:
            wav = d / "raw" / f"{v}.raw.wav"
            rl.render(d / f"{v}.mid", wav)
            x = rl.read_wav(wav)
            raw[v] = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
        l = {v: rl.lufs(raw[v]) for v in VERSIONS}
        pk = {v: float(np.max(np.abs(raw[v]))) for v in VERSIONS}
        target = float(np.mean(list(l.values())))
        for v in VERSIONS:
            if pk[v] > 0:
                target = min(target, l[v] + 20 * np.log10(10 ** (-1 / 20) / pk[v]))
        gains = {v: target - l[v] for v in VERSIONS}
        clips, pieces, t, timeline = {}, [], 0.0, []
        gap = np.zeros((int(rl.GAP * rl.SR), 2))
        for v in VERSIONS:
            clips[v] = raw[v] * 10 ** (gains[v] / 20)
            rl.write_wav(d / f"{v}.wav", clips[v])
            timeline.append({"version": v, "start_s": round(t, 3), "end_s": round(t + secs, 3), "music_end_s": round(t + BARS * 4 * 60 / tempo, 3)})
            pieces += [clips[v], gap]; t += secs + rl.GAP
        rl.write_wav(d / "comparison_ABCD.wav", np.concatenate(pieces[:-1]))
        info = {"target_lufs": target, "tempo_bpm": tempo, "clip_seconds": secs, "timeline": timeline,
                "versions": {v: {"raw_lufs": l[v], "raw_peak_dbfs": 20 * np.log10(max(pk[v], 1e-9)), "gain_db": gains[v],
                                 "matched_lufs": rl.lufs(clips[v])} for v in VERSIONS}}
        (d / "render_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        manifest["songs"][slug] = info
        print(slug, {v: round(gains[v], 2) for v in VERSIONS}, round(target, 1))
    (OUT / "render_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
