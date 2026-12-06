"""Compare generated snippets between baseline (step 2800) and fine-tuned (step 400)."""

import json
from pathlib import Path
import pretty_midi

styles = [
    "01_driving_rock_chorus_8bar",
    "02_groove_verse_8bar",
    "03_heavy_bridge_4bar",
    "04_tight_intro_4bar",
]

for style in styles:
    p_base = Path("exports/generated_step2800") / style
    p_ft = Path("exports/generated_ft_lr") / style
    meta_b = json.loads((p_base / "meta.json").read_text())
    meta_f = json.loads((p_ft / "meta.json").read_text())

    pm_d_b = pretty_midi.PrettyMIDI(str(p_base / meta_b["files"]["drums"]))
    pm_b_b = pretty_midi.PrettyMIDI(str(p_base / meta_b["files"]["bass"]))

    pm_d_f = pretty_midi.PrettyMIDI(str(p_ft / meta_f["files"]["drums"]))
    pm_b_f = pretty_midi.PrettyMIDI(str(p_ft / meta_f["files"]["bass"]))

    d_b = pm_d_b.instruments[0].notes
    d_f = pm_d_f.instruments[0].notes
    b_b = pm_b_b.instruments[0].notes
    b_f = pm_b_f.instruments[0].notes

    print(f"\n=======================================================")
    print(f"Style: {style} ({meta_b['label']}, {meta_b['n_bars']} bars, {meta_b['tempo_bpm']} BPM)")
    print(f"=======================================================")
    print(f"  [Step 2800 Baseline]")
    print(f"    Drums: {len(d_b)} hits | Kicks: {sum(1 for n in d_b if n.pitch==36)}, "
          f"Snares: {sum(1 for n in d_b if n.pitch==38)}, "
          f"Hats: {sum(1 for n in d_b if n.pitch in (42,44,46))}, "
          f"Crashes: {sum(1 for n in d_b if n.pitch==49)}")
    print(f"    Bass : {len(b_b)} notes | Pitches: {min(n.pitch for n in b_b)}..{max(n.pitch for n in b_b)} | "
          f"Pitch classes: {sorted(set(n.pitch for n in b_b))}")

    print(f"  [Fine-Tuned LR]")
    print(f"    Drums: {len(d_f)} hits | Kicks: {sum(1 for n in d_f if n.pitch==36)}, "
          f"Snares: {sum(1 for n in d_f if n.pitch==38)}, "
          f"Hats: {sum(1 for n in d_f if n.pitch in (42,44,46))}, "
          f"Crashes: {sum(1 for n in d_f if n.pitch==49)}")
    print(f"    Bass : {len(b_f)} notes | Pitches: {min(n.pitch for n in b_f)}..{max(n.pitch for n in b_f)} | "
          f"Pitch classes: {sorted(set(n.pitch for n in b_f))}")
