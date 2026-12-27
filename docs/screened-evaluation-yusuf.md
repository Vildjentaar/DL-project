# Screened comparison decision

Yusuf approved Demirhan's common 70-group population for preliminary comparisons on 23 December 2026. Use the same composition IDs and the same window and motif placements for the reference, rule-based and learned conditions. Keep full v2 results and preliminary results separately identified. The three GigaMIDI checkpoints remain ineligible for independent claims on full v2. [Demirhan's evaluation note](https://github.com/Vildjentaar/DL-project/blob/a7f80f7f0ed52bcb8d10fb71c3901f1c3382d485/docs/symbolic-cover-evaluation-note.md)

Run the four additional MIDI metrics first on the existing six compositions. Preserve the selected group IDs and report the six paired results before expanding to the 70. Exact IDs and MIDI windows must come from Demirhan's run. Calibration is independent and requires the three agreed source compositions and their window definitions.

## Local scoring input

`scripts/score_screened_midi.py` reads JSON with `approved_group_ids` and `cases`. Each case has `id`, `bars` and `motif_spans` as zero-based, half-open sixteenth-note step ranges. Supply `reference`, `rule_based` and `learned` objects for each case. Each has `midi` relative to the input JSON, and zero-based MIDI track-index lists `lead_tracks` and `riff_tracks`. Use `gold_chord_markers: true` on the reference only if its chord markers are checked reference labels. MIDI files should already be aligned to the same 4/4 window.

Run from the project root.

```powershell
$env:PYTHONPATH = 'src'
python scripts/score_screened_midi.py path/to/paired_inputs.json path/to/paired_scores.json
```

The script compares inferred chords to checked markers when supplied and flags reference-MIDI inference otherwise. Activity is the count of bass, harmonic backing and drum attacks per bar. Accent agreement is event F1 by role on positions with velocity above the track median. Riff consistency compares recurrence cells within each condition by relative onset and pitch class normalized to the first note. Empty cells and undefined correlations are reported explicitly. These definitions are proposals for the joint comparison.
