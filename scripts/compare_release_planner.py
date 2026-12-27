"""Measure the clean planner against a fixed accompaniment plan inside Mode E."""

import csv
import json
from statistics import mean
from unittest.mock import patch

import numpy as np
from mido import MidiFile, tempo2bpm

from prepare_screened_bundle import generated_spec, restore_reference
from run_integration_eval_v3 import CLEAN_CKPT, EXPECTED_CLEAN_SHA, H, METRICS, PKG, V2_OUT, sha256_file
from score_screened_midi import score_case
from songgen.cover import band_cover
from songgen.cover.band_plan import CHORDS, STEPS, monophonic, pitch_histogram
from songgen.cover.pilot_data import read_parts_for_window


def fixed_plan(_model, notes, bars, _style):
    """Use the strongest melodic pitch class and a straight 4/4 backbeat."""
    slots = bars * 16 // STEPS
    groove = np.zeros((slots, 5, STEPS), dtype=np.float32)
    for role, attacks in enumerate(((0, 2, 4, 6), (0, 2, 4, 6), (0,), (4,), (0, 2, 4, 6))):
        groove[:, role, list(attacks)] = 1.0
    root = 0
    harmony = []
    for slot in range(slots):
        histogram = pitch_histogram(notes, slot * STEPS, (slot + 1) * STEPS)
        if histogram.any():
            root = int(histogram.argmax())
        harmony.append(CHORDS.index((root, 2)))
    return harmony, groove


def main():
    out = H / "outputs/arrangement_release_candidate/planner_ablation"
    out.mkdir(parents=True, exist_ok=True)
    if sha256_file(CLEAN_CKPT) != EXPECTED_CLEAN_SHA:
        raise ValueError("Unexpected clean planner SHA-256")
    model = band_cover.load_planner(CLEAN_CKPT)
    with (PKG / "run_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["group_key_v2"]: row for row in csv.DictReader(stream)}
    with (V2_OUT / "coverage_comparison_v1_vs_v2.csv").open(encoding="utf-8-sig", newline="") as stream:
        groups = [row["group_key"] for row in csv.DictReader(stream) if row["v2_status"] == "evaluated"]
    previous = json.loads((V2_OUT / "paired_scores_A_vs_B_v2.json").read_text(encoding="utf-8"))
    windows = {row["id"]: row["window"] for row in previous["cases"]}
    results = []
    for group in groups:
        source_path = PKG / manifest[group]["midi_file"]
        start_bar, bars = (int(windows[group][field]) for field in ("start_bar", "bars"))
        source = MidiFile(source_path)
        parts, reason = read_parts_for_window(source_path.read_bytes(), start_bar, bars)
        if reason != "ok":
            raise ValueError(f"{group}: {reason}")
        lead_key, _ = band_cover.select_lead_key_for_window(parts, None, start_bar, bars)
        start, end = (start_bar - 1) * 16, (start_bar - 1 + bars) * 16
        notes = [(pos - start, pitch, min(duration, end - pos))
                 for pos, pitch, duration in monophonic(parts[lead_key]) if start <= pos < end]
        bpm = next((round(tempo2bpm(msg.tempo)) for msg in source.merged_track if msg.type == "set_tempo"), 120)
        bpm = int(np.clip(bpm, 30, 300))
        case_dir = out / group.replace(":", "_")
        fixed = case_dir / "fixed.mid"
        learned = case_dir / "learned.mid"
        args = (model, source, parts, lead_key, notes, bars, bpm, "metal")
        options = dict(mode="E", start_bar=start_bar, use_markers=False, preserve_source_lead=True)
        band_cover.write_source_aware_cover(learned, *args, **options)
        with patch.object(band_cover, "plan", fixed_plan):
            band_cover.write_source_aware_cover(fixed, *args, **options)
        ref = case_dir / "reference.mid"
        guitars, _ = restore_reference(source_path, ref, start_bar, bars)
        result = score_case(out, {
            "id": group,
            "bars": bars,
            "motif_spans": [[0, 16], [64, 80]],
            "reference": {"midi": str(ref), "lead_tracks": [], "riff_tracks": guitars},
            "rule_based": generated_spec(fixed),
            "learned": generated_spec(learned),
        })
        result["outputs_identical"] = fixed.read_bytes() == learned.read_bytes()
        results.append(result)

    metrics = {}
    for name, extract in METRICS.items():
        pairs = [(extract(row["conditions"]["rule_based"]), extract(row["conditions"]["learned"]))
                 for row in results]
        valid = [(a, b) for a, b in pairs if a is not None and b is not None]
        metrics[name] = {"pairs": len(valid)} | ({
            "fixed": mean(a for a, _ in valid),
            "learned": mean(b for _, b in valid),
            "delta": mean(b - a for a, b in valid),
        } if valid else {})
    report = {"checkpoint_sha256": EXPECTED_CLEAN_SHA, "groups": len(results), "metrics": metrics,
              "identical_midi_pairs": sum(row["outputs_identical"] for row in results), "cases": results}
    (out / "planner_ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
