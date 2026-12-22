# S0.2 Checkpoint Eligibility Report

This report finalizes the checkpoint provenance audit using the original training artifacts supplied by Yusuf. It replaces the earlier bucket-based assessment with actual prepared-window membership where the evidence allows, and it separates confirmed training contamination from potential exposure, model-selection exposure and unresolved risk. No evaluation partition was modified and no retraining was initiated.

## Verified evidence

The bundle `symbolic_cover_original_training_artifacts.zip` was extracted to the git-ignored `data/provenance/original_artifacts/`. All 690 packaged files match the bundle's SHA-256 binding, all six checkpoint binaries match `checkpoints.sha256`, the local lead-corpus archive `data.zip` hashes to the supplied `dc37900b...a91a8ba`, and the pinned POP909-CL archive hashes to `d18882cb...5269b4a7`. The controlled and fixed-evaluation window manifests agree with their companion NPZ row counts (8,590, 6,733 and 5,416 windows), every window MD5 resolves in the unified manifest, and the POP909 harmony split verifies at 570/137/126 songs with 4,724/1,213/1,011 windows. The V3 metal-expanded and controlled corpora are identical in membership; they differ in loss weighting, not data.

## Membership reconstruction

The controlled V3 corpus has 7,294 training, 612 validation and 684 test windows over 2,119 source files. The fixed-evaluation reference has 5,437/612/684 windows over 1,624 files; its validation and test windows are identical to the controlled ones. Broad-corpus receipts cover 109,423 accepted source files across 7,576 repaired composition groups, of which the `v2_train_*` shards cover 83,536 files across 2,797 groups. Receipts identify accepted source files per shard and are a conservative superset of consumed rows, not a row-level manifest.

| Checkpoint | Confirmed held-out groups in training | Potential from broad superset | Model-selection exposure | Historical test exposure | Eligibility |
|---|---:|---:|---:|---:|---|
| `band_planner.pt` | 6 | 0 | 1 | 0 | Not eligible |
| `character_groove.pt` | 4 | 25 | 1 (reference validation) | 0 | Not eligible |
| `arrangement_density.pt` | 5 | 16 | 1 (controlled validation) | 0 | Not eligible |
| `joint_motif.pt` | 0 | 0 | 0 | 0 | Provisionally eligible |
| `recurrence_boundaries.pt` | 0 | 0 | 0 | 0 | Provisionally eligible |
| `lead_rhythm.pt` | 0 | 0 | 0 | 0 | Eligible |

The confirmed overlaps are held-out groups with style-labelled windows actually present in the training split: for the band planner two motif-evaluation groups (MB-EVAL-005 Bad Company, MB-EVAL-009 Avril Lavigne) and four target cover-evaluation groups (Katatonia, P.O.D twice, The Beach Boys); the character and density models share the same controlled corpus, and their broad-shard supersets additionally reach 17 and 11 target cover groups, 3 and 1 motif-evaluation groups, and 5 and 4 non-target groups. One further group (Mad Caddies, non-target cover evaluation) sits in the reference validation partition and is therefore model-selection exposure rather than training contamination. `character_groove.pt` also inherits the band planner exposure because its deployed path depends on the V4 planner.

## POP909 exposure

The original harmony split verifies at 570/137/126 songs. All 906 POP909-CL members were fingerprinted with the same transposition-invariant bottom-k MinHash estimator as S0.13 and compared against the 158 held-out compositions that have fingerprints. The maximum observed Jaccard was below 0.30, the project's ambiguity threshold, so no exact, probable or strong musical identity match was found. This is meaningful evidence that the POP909-trained checkpoints (`joint_motif`, `recurrence_boundaries`) and the POP909 fine-tuning component of the band planner do not directly reuse held-out musical material. It is not absolute proof, because fingerprints can miss heavily reworked alternate arrangements, but the POP909 component does not add contamination beyond the GigaMIDI base.

## Experimental consequences

The three GigaMIDI-based checkpoints are contaminated for independent held-out evaluation and must not be used to claim held-out generation performance. Two corrections are defensible. The least disruptive is per-checkpoint evaluation subsets that exclude the affected groups for each checkpoint, which requires no partition or model change: the band planner would retain 10 of 12 motif-evaluation groups, 46 of 50 target cover groups and all 38 non-target cover groups, while the character model would retain 8-11 motif groups, 30-47 target groups and 33 non-target groups depending on whether superset exposure is treated conservatively. The stronger correction is controlled retraining of the band planner, character adapter and density model with every v2 held-out group excluded from their training data; the checkpoints are small and the training scripts exist, but the cost and final architecture dependence must be decided by the project owner. Retraining is recorded as recommended if these components are to support final comparative claims, and neither correction has been executed.

## Completeness and unresolved items

Controlled corpora and POP909 are complete for this analysis. Broad-shard membership is a superset because the V6 sampled rows and the exact shard list are unavailable; the confirmed reference overlap already determines ineligibility, so this uncertainty does not change the conclusion. Artist-level independence remains unestablished, and per-work licensing is still unresolved. The v2 evaluation partitions remain authoritative and unchanged.

## Acceptance and usage policy (2026-12-18)

The project owner accepted this audit as the completion of S0.2 within its provenance auditing scope, preserving the residual uncertainty about exact V6 sampled-row membership. This document is the authoritative checkpoint eligibility specification, and the verified artifacts, checkpoint hashes, exposure mappings and POP909 overlap results are preserved with the 271-test baseline.

| Checkpoint | Authorized use | Independent v2 held-out evaluation |
|---|---|---|
| `band_planner.pt`, `character_groove.pt`, `arrangement_density.pt` | Exploratory development, integration testing, preliminary listening | Not authorized |
| `joint_motif.pt`, `recurrence_boundaries.pt` | Provisional eligibility with documented fingerprint limitation | Conditional |
| `lead_rhythm.pt` | Verified eligibility | Authorized |

Controlled retraining is adopted as the preferred strategy for the final comparative generation experiments, prioritizing the band planner; retraining of the character groove and density models depends on their demonstrated necessity in the final architecture. Any future controlled retraining must exclude every reserved held-out composition identity, account for inherited checkpoint exposure, apply the approved genre eligibility policy where relevant, and produce complete original-run training manifests, configurations, dataset fingerprints and reproducibility records. Fine-tuning contaminated weights alone will not be interpreted as eliminating historical training exposure. Retraining is not initiated now: the final architecture, training budget and applicable dataset permissions must be established first.

As a contingency if retraining proves impractical, checkpoint-specific clean evaluation subsets are preserved as a documented option rather than a new partition. Any comparative experiment using such subsets must evaluate all systems on one common, conservatively screened evaluation population so that differences between checkpoints cannot be mistaken for differences in evaluation material.
