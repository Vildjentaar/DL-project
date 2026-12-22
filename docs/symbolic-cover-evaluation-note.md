# Evaluation note for the symbolic-cover handoff

This note accompanies `docs/S0_2_Checkpoint_Eligibility.md` and summarizes what the dataset/provenance side found about the six checkpoints, plus a screened evaluation population and a first three-condition run. It is written for the next evaluation round with Demirhan and Yusuf. Nothing here modifies the v2 evaluation partitions.

## Checkpoint provenance

The original training artifacts were supplied and verified: all packaged file hashes, the six checkpoint binaries, the local lead archive and the pinned POP909-CL archive match their recorded SHA-256 values. Joining the actual controlled-corpus windows, the fixed-evaluation reference and broad-shard receipts to the v2 partitions established that the three GigaMIDI-based checkpoints trained on held-out material.

| Checkpoint | Confirmed held-out groups in training | Potential from broad superset | Eligible for independent held-out evaluation |
|---|---:|---:|---|
| `band_planner.pt` | 6 | 0 | No |
| `character_groove.pt` | 4 | 25 | No |
| `arrangement_density.pt` | 5 | 16 | No |
| `joint_motif.pt` | 0 | 0 | Provisionally yes |
| `recurrence_boundaries.pt` | 0 | 0 | Provisionally yes |
| `lead_rhythm.pt` | 0 | 0 | Yes |

The band planner is the priority for controlled retraining. The three contaminated checkpoints remain usable for exploratory development and preliminary listening, but not for claims on the full v2 held-out benchmark.

## Screened evaluation population

For a common comparison across the three GigaMIDI checkpoints, exclude the union of their confirmed, potential and model-selection groups. That removes 30 of the 100 held-out groups and leaves **70 screened groups**: 8 motif-evaluation, 30 target cover-evaluation and 32 non-target cover-evaluation. Any comparison using a subset must use this same conservatively screened population for every system.

For speed, a fast subset of two groups per partition (six compositions, salted hash ranking, distinct composition keys and artists) was selected:

| Partition | Artist - title |
|---|---|
| motif_eval | Metallica - The Unforgiven (5) |
| motif_eval | Earth Wind And Fire - Sunday Morning |
| cover_eval_target | Great White - Save Your Love (2) |
| cover_eval_target | Iron Butterfly - In-A-Gadda-Da-Vida |
| cover_eval_non_target | Trad. - Down to the River to Pray |
| cover_eval_non_target | Felix Pascal - Schach Matt |

The duplication audit over these six groups found no group in any checkpoint's training or model-selection membership, no shared composition key across groups and no shared artist across groups. Records inside one repaired group may still be alternate arrangements of one composition; that is intended grouping, not cross-selection duplication.

## Three-condition run

From the same extracted motif input (S2 extractor, top-ranked group) each composition was rendered in an eight-bar window as (a) the source reference accompaniment, (b) the rule-based prototype with structured recurrence and (c) the learned band planner with the same two motif placements. Rule-based and learned both realise every planned motif cell (6/6). Mean event Jaccard on sixteenth-normalized (position, pitch) events is 0.090 between reference and rule-based, 0.080 between reference and learned, and 0.231 between the two generated conditions. These are similarity measurements, not quality scores: the reference is the original arrangement, so low overlap with generated accompaniment is expected, and the 0.23 overlap between the two generator paths shows they share some material while differing substantially.

## Requests and next steps

Please confirm the screened population or propose a different common subset. If you want the potential broad-shard exposure narrowed to exact rows, the V6 shard list and sampling records would be needed; a receipt-based superset is already available. The captured run report is `data/integration/screened_eval/report.json` and the runner is `scripts/run_screened_eval.py`. Next on our side is S1 calibration annotation; next on the shared evaluation side is applying the remaining side-by-side metrics (chord root/quality, activity correlation, accent agreement, riff consistency) to this screened population.
