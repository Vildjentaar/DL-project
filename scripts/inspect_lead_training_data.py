"""Deep inspection of lead guitar training data, context lengths, and generation settings."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from songgen.tokens import vocab as V
from songgen.tokens.dataset import ChunkRoleDataset
from songgen.tokens.encode import decode_bars

print("=== 1. CONTEXT LENGTH ANALYSIS IN TRAINING DATA ===")
tokens_dir = Path("data/tokens_guitar")
train_ds = ChunkRoleDataset(tokens_dir, "train", max_len=4096, train=False, target_roles=["lead"])
print(f"Total lead training examples: {len(train_ds)}")

# Sample 1500 examples to measure prompt and target lengths
n_sample = min(1500, len(train_ds))
rng = np.random.default_rng(42)
sample_indices = rng.choice(len(train_ds), size=n_sample, replace=False)

prompt_lens = []
target_lens = []
total_lens = []
has_ref_cnt = 0
has_prev_cnt = 0
ctx_roles_cnt = Counter()

# Also measure note-level musicality in the ground truth targets
notes_per_chunk = []
distinct_pitches_per_chunk = []
monophonic_rate = []
pitch_entropy_list = []
empty_bars_count = []
step_sizes = []

for idx in sample_indices:
    item = train_ds[idx]
    ids = item["input_ids"].tolist()
    ts = item["target_start"]
    prompt = ids[:ts]
    target = ids[ts:-1]  # exclude EOS

    prompt_lens.append(len(prompt))
    target_lens.append(len(target))
    total_lens.append(len(ids))

    if V.REF in prompt:
        has_ref_cnt += 1
    if V.PREV in prompt:
        has_prev_cnt += 1
    if V.CTX in prompt:
        for r in ("drums", "bass", "rhythm"):
            if V.role_id(r) in prompt:
                ctx_roles_cnt[r] += 1

    # Decode target bars to inspect musicality of training targets
    try:
        events, n_bars = decode_bars("lead", target)
        notes_per_chunk.append(len(events))
        if events:
            pitches = [e.value for e in events]
            distinct_pitches_per_chunk.append(len(set(pitches)))
            
            # Count steps between consecutive notes
            p_arr = np.array(pitches)
            if len(p_arr) > 1:
                diffs = np.abs(np.diff(p_arr))
                step_sizes.extend(diffs.tolist())

            # Check bars occupied
            bars_with_notes = set(e.bar for e in events)
            empty_bars_count.append(n_bars - len(bars_with_notes))
        else:
            distinct_pitches_per_chunk.append(0)
            empty_bars_count.append(n_bars)
    except Exception:
        pass

p_lens = np.array(prompt_lens)
t_lens = np.array(target_lens)
tot_lens = np.array(total_lens)

print(f"Prompt length : median {np.median(p_lens):.0f}, p95 {np.percentile(p_lens, 95):.0f}, max {np.max(p_lens)} tokens")
print(f"Target length : median {np.median(t_lens):.0f}, p95 {np.percentile(t_lens, 95):.0f}, max {np.max(t_lens)} tokens")
print(f"Total length  : median {np.median(tot_lens):.0f}, p95 {np.percentile(tot_lens, 95):.0f}, max {np.max(tot_lens)} tokens (cap 4096)")
print(f"Context utilization: max sequence is {np.max(tot_lens)} / 4096 ({np.max(tot_lens)/4096:.1%})")
print(f"Presence in prompt:")
print(f"  REF present : {has_ref_cnt / n_sample:.1%}")
print(f"  PREV present: {has_prev_cnt / n_sample:.1%}")
print(f"  CTX drums   : {ctx_roles_cnt['drums'] / n_sample:.1%}")
print(f"  CTX bass    : {ctx_roles_cnt['bass'] / n_sample:.1%}")
print(f"  CTX rhythm  : {ctx_roles_cnt['rhythm'] / n_sample:.1%}")

print("\n=== 2. MUSICAL STRUCTURE OF LEAD TRAINING TARGETS ===")
npc = np.array(notes_per_chunk)
dpc = np.array(distinct_pitches_per_chunk)
ebc = np.array(empty_bars_count)
steps = np.array(step_sizes)

print(f"Notes per chunk : median {np.median(npc):.0f}, mean {np.mean(npc):.1f}, p95 {np.percentile(npc, 95):.0f}, min {np.min(npc)}, max {np.max(npc)}")
print(f"Distinct pitches per chunk: median {np.median(dpc):.0f}, mean {np.mean(dpc):.1f}, min {np.min(dpc)}, max {np.max(dpc)}")
print(f"Fraction of chunks with <= 2 distinct pitches (drone/riff/pedal): {(dpc <= 2).mean():.1%}")
print(f"Fraction of chunks with 1 distinct pitch (single-note stagnation): {(dpc == 1).mean():.1%}")
print(f"Fraction of chunks with >= 5 distinct pitches (melodic phrasing): {(dpc >= 5).mean():.1%}")
print(f"Empty bars per chunk: median {np.median(ebc):.0f}, mean {np.mean(ebc):.1f} bars out of ~5-8 bars")
print(f"Fraction of chunks with 0 empty bars (continuous play): {(ebc == 0).mean():.1%}")

print("\nMelodic step distribution (consecutive notes in training targets):")
step_0 = (steps == 0).mean()
step_small = ((steps >= 1) & (steps <= 4)).mean()
step_med = ((steps >= 5) & (steps <= 7)).mean()
step_leap = (steps >= 8).mean()
print(f"  Step = 0 (repeated exact pitch): {step_0:.1%}")
print(f"  Step 1..4 semitones (step/third): {step_small:.1%}")
print(f"  Step 5..7 semitones (4th/5th)  : {step_med:.1%}")
print(f"  Step >= 8 semitones (octave/leap): {step_leap:.1%}")

print("\n=== 3. TRACK SOURCE AND PICKER AUDIT FOR LEAD ===")
picks = pd.read_parquet("data/parquet/picks_guitar_v1.parquet")
lead_picks = picks[picks.role == "lead"]
tracks = pd.read_parquet("data/parquet/tracks.parquet").set_index(["song_id", "track_idx"])

lead_programs = Counter()
lead_polyphonies = []
lead_notes_per_bar = []
lead_names = Counter()

for row in lead_picks.itertuples():
    ti = int(row.track_idxs[0])
    if (row.song_id, ti) in tracks.index:
        trk = tracks.loc[(row.song_id, ti)]
        prog = int(trk.program)
        lead_programs[prog] += 1
        lead_polyphonies.append(float(trk.mean_polyphony))
        lead_notes_per_bar.append(float(trk.notes_per_bar))
        name = str(trk.name).strip().lower()
        if name:
            lead_names[name] += 1

print(f"Total picked lead tracks: {len(lead_picks)}")
print(f"Polyphony distribution: median {np.median(lead_polyphonies):.2f}, p95 {np.percentile(lead_polyphonies, 95):.2f}")
print(f"Notes per bar: median {np.median(lead_notes_per_bar):.1f}, p95 {np.percentile(lead_notes_per_bar, 95):.1f}")
print("GM Programs chosen as lead:")
for p, cnt in lead_programs.most_common(8):
    from songgen.data.roles_schema import gm_program_name
    print(f"  Prog {p:>2} ({gm_program_name(p):<25}): {cnt:>5} tracks ({cnt/len(lead_picks):.1%})")

print("Top 10 track names in MIDI picked as lead:")
for name, cnt in lead_names.most_common(10):
    print(f"  '{name}': {cnt}")
