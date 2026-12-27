"""Score all 70 screened groups from per-group runner outputs (report.json format).

Reuses score_case (score_screened_midi.py) and restore_reference (prepare_screened_bundle.py).
The runner's own reference.mid is never used for chords/accents: the same eight bars are re-cut
from the verified source MIDI with channels, programs and velocities preserved.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from prepare_screened_bundle import generated_spec, restore_reference
from score_screened_midi import CONDITIONS, score_case

PARTITIONS = ("motif_eval", "cover_eval_target", "cover_eval_non_target")
METRICS = {
    "root_accuracy": lambda c: c["root_accuracy"],
    "root_and_major_minor_accuracy": lambda c: c["root_and_major_minor_accuracy"],
    "bar_activity_correlation": lambda c: c["bar_activity_correlation"],
    "accent_f1": lambda c: c["accent_f1"],
    "riff_repeat_f1": lambda c: c["riff_consistency"]["mean_f1"],
}


def collect_reports(dirs):
    found = {}
    for root in dirs:
        for report in sorted(Path(root).glob("groups/*/report.json")):
            data = json.loads(report.read_text(encoding="utf-8"))
            for record in data["records"]:
                if record["group_key"] in found:
                    raise ValueError(f"duplicate group {record['group_key']}")
                found[record["group_key"]] = (report.parent, record, data)
    return found


def build_case(gdir, record, out, use_runner_reference_dir):
    group = record["group_key"]
    base = group.replace(":", "_")
    source = gdir / f"{base}.source.mid"
    start, bars = record["window"]["start_bar"], record["window"]["bars"]
    reference = out / "restored_reference" / f"{base}.reference_restored.mid"
    reference.parent.mkdir(parents=True, exist_ok=True)
    guitar, channels = restore_reference(source, reference, start, bars)
    case = {"id": group, "bars": bars, "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(reference), "lead_tracks": [], "riff_tracks": guitar}}
    for name in CONDITIONS[1:]:
        case[name] = generated_spec(Path(record["conditions"][name]["midi"]) if Path(record["conditions"][name]["midi"]).is_absolute()
                                    else gdir / Path(record["conditions"][name]["midi"]).name)
    return case, channels


def mean_n(values):
    values = [v for v in values if v is not None]
    return (float(np.mean(values)) if values else None), len(values)


def summarize(rows):
    result = {"n_songs": len(rows), "metrics": {}}
    for metric, getter in METRICS.items():
        entry = {}
        paired = []
        for row in rows:
            r, l = getter(row["conditions"]["rule_based"]), getter(row["conditions"]["learned"])
            if r is not None and l is not None:
                paired.append((r, l, getter(row["conditions"]["reference"])))
        for name in CONDITIONS[1:]:
            vals = [getter(row["conditions"][name]) for row in rows]
            mean, n = mean_n(vals)
            entry[name] = {"mean_all_measurable": mean, "n_measurable": n}
        entry["paired_common_set"] = {
            "n_songs": len(paired),
            "rule_based_mean": float(np.mean([p[0] for p in paired])) if paired else None,
            "learned_mean": float(np.mean([p[1] for p in paired])) if paired else None,
        }
        ref_mean, ref_n = mean_n([getter(row["conditions"]["reference"]) for row in rows])
        entry["reference_self_check"] = {"mean": ref_mean, "n_measurable": ref_n}
        result["metrics"][metric] = entry
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (args.package / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    expected = [row["group_key_v2"] for row in manifest]
    meta = {row["group_key_v2"]: row for row in manifest}
    found = collect_reports(args.run_dirs)
    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    if len(expected) != 70 or len(set(expected)) != 70 or extra:
        raise ValueError(f"manifest identity problem: expected={len(expected)} extra={extra}")
    cases, rows, failures = [], [], []
    for group in expected:
        if group not in found:
            continue
        gdir, record, _ = found[group]
        try:
            case, channels = build_case(gdir, record, out, True)
            scored = score_case(out, case)
            row = {**scored, "artist": record["artist"], "title": record["title"],
                   "partition": record["partition"], "is_pilot": meta[group]["is_pilot"],
                   "composition_id": record["composition_id"], "window": record["window"],
                   "restored_source_channels": channels,
                   "chord_reference_note": "chords inferred from restored source MIDI, not hand-labelled"}
            cases.append(case)
            rows.append(row)
        except Exception as exc:  # keep scoring the remaining groups
            failures.append({"group_key": group, "error": f"{type(exc).__name__}: {exc}"})
    for row in rows:
        if row["partition"] != meta[row["id"]]["partition"]:
            raise ValueError(f"partition mismatch {row['id']}")
    (out / "paired_inputs.json").write_text(json.dumps({"approved_group_ids": expected, "cases": cases},
                                                      indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "paired_scores.json").write_text(json.dumps({"groups_scored": len(rows), "cases": rows},
                                                      indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                            encoding="utf-8")
    summary = {"expected_groups": 70, "groups_scored": len(rows), "missing_groups": missing,
               "scoring_failures": failures,
               "overall": summarize(rows),
               "by_partition": {p: summarize([r for r in rows if r["partition"] == p]) for p in PARTITIONS}}
    (out / "summary_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                            encoding="utf-8")
    columns = ["group_key", "partition", "is_pilot", "artist", "title", "chord_reference", "condition"] + list(METRICS) + \
        ["accent_events", "reference_accent_events", "riff_nonempty_placements"]
    with (out / "per_song_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            for name in CONDITIONS:
                c = row["conditions"][name]
                writer.writerow([row["id"], row["partition"], row["is_pilot"], row["artist"], row["title"],
                                 row["chord_reference"], name] +
                                ["" if getter(c) is None else f"{getter(c):.6f}" for getter in METRICS.values()] +
                                [c["accent_events"], c["reference_accent_events"],
                                 c["riff_consistency"]["nonempty_placements"]])
    print(json.dumps({"groups_scored": len(rows), "missing": len(missing), "failures": failures}))


if __name__ == "__main__":
    main()
