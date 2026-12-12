# Dataset audit report - städrock

Manifest: `data/manifests/starock-v1.{songs,tracks}.parquet` (gitignored)
Tool: `src/songgen/data/manifest.py` · Schema version 1
Audited: 17,229 MIDI files under `data/`

## TL;DR

- 17,229 compositions, **279 parse errors** (1.6%), **7,924 kept** by the project filters.
  The implementation plan reports 7,942 passing preprocessing - the two agree within 18 files.
- **77.6%** are stable 4/4. **68.7%** have at least three arrangement roles, **25.1%** have all four.
- After filtering: **5,761** kept songs with >=3 roles and **2,139** with all four roles.
- Fuzzy near-duplicate detection groups **6,830 files into 2,681 clusters**; **435 clusters
  span more than one artist**, so artist-level splits alone do not prevent leakage.
- The LMD-matched / Tagtraum comparison is still pending: the archives are not on this
  machine. The adapter is implemented and unit-tested with a synthetic archive.

## Method

One shared analysis path for both datasets (`songgen.data.manifest`):

- MIDI parsing with `pretty_midi`; the same sixteenth-note grid tolerance, 4/4 rule,
  tempo spread, bar edges and song filters as `data/scan.py` / `data/filters.py`.
- Role hints from GM programs plus the thresholds in `data/roles_guitar.py`
  (drums, bass 32-39, guitar 24-31 split into lead/rhythm by mean polyphony).
- Identity: `composition_key = normalized(artist) | normalized(title)`.
- Splits: the existing stable artist hash from `data/splits.py`.
- Near-duplicates: bottom-64 MinHash over transposition-invariant 4-note shingles
  `(pitch interval, onset gap)`, LSH banding (16 bands x 4 rows), bottom-k Jaccard >= 0.5,
  union-find clustering.

## Quality metrics

| Metric | Value |
| --- | ---: |
| Compositions | 17,229 |
| Parse-ok rate | 98.4% |
| Kept after filters | 45.99% (7,924) |
| Stable 4/4 rate | 77.6% |
| >=3 roles | 68.7% |
| All 4 roles | 25.1% |
| Mean tracks | 9.88 |
| Mean pitched tracks | 8.35 |
| Mean polyphony | 1.73 |
| Median bars | 107 |
| P90 bars | 154 |
| Exact duplicate rate | 0.0% |
| Near-duplicate rate | 39.6% of files |

## Drop reasons

| Reason | Files |
| --- | ---: |
| kept | 7,924 |
| not 4/4 or time-signature change | 3,586 |
| poor grid fit | 2,759 |
| unstable tempo | 2,552 |
| parse error | 279 |
| too short | 84 |
| too long | 26 |
| too few tracks | 19 |

Note: the "kept" filter already requires 4/4, so every kept song is 4/4 by construction.

## Role coverage

Across 170,209 non-empty tracks: `other` 97,929, drums 26,310, rhythm guitar 18,014,
bass 17,418, lead guitar 10,538.

Most common role sets:

| Roles | Songs |
| --- | ---: |
| bass, drums, rhythm | 5,313 |
| bass, drums, lead, rhythm | 4,328 |
| bass, drums | 2,753 |
| bass, drums, lead | 1,921 |
| (none) | 1,070 |

## Splits

Artist-hash split, stable across runs: train 15,798 / val 879 / test 552.

## Duplicates and leakage

- Exact duplicates by SHA-256: none.
- Fuzzy clusters: 6,830 files in 2,681 clusters (1,774 pairs, 560 triples, 199 quads,
  148 size-5, tail up to 10). Examples: `Roxette/Spending_My_Time.{1..7}.mid` plus the
  Spanish edition, `Nirvana/Smells_Like_Teen_Spirit.*`, `ABBA/Fernando.*`.
- **435 of 2,681 clusters span multiple artists.** Splitting by artist alone leaves
  near-duplicates in different splits.
- Recommendation: assign splits per `dedupe_group` (cluster representative), not per artist,
  and drop or group duplicates before any training run.

## Relationship to the implementation plan

- Kept count matches the plan's 7,942 almost exactly.
- The plan's 373 / 314 / 145 "rock/metal candidates" are a genre shortlist; this audit is
  genre-agnostic over the whole collection.
- The plan's three dataset roles map cleanly: städrock = target-style training + motif
  development; LMD/Tagtraum = genre-labelled breadth and held-out evaluation once provided.

## What Yusuf should do next

1. **Freeze this manifest** as the target-style dataset reference and regenerate it with:
   `python -m songgen.data.manifest build --source starock --data data --out data/manifests`
2. **Fix leakage before training**: use `dedupe_group` for splits. 435 clusters cross
   artist boundaries, so the current artist-only split is not sufficient.
3. **Prioritize S1 (annotation benchmark) and S2 (deterministic extraction)**, per plan §17.
   The `motif-cover-pilot` branch trains at S7 before the S5 representation gate; its own
   numbers show no motif sensitivity (NLL 1.3645 correct vs 1.3556 transposed vs 1.3380
   absent), so more training is unlikely to settle the question.
4. **Run the LMD-matched / Tagtraum comparison on your machine** - the archives live
   there, not in this workspace:
   ```powershell
   python -m songgen.data.manifest build --source lmd_tagtraum `
       --lmd lmd_matched.tar.gz --labels msd_tagtraum_cd2c.cls.zip --genre Rock --out data/manifests
   python -m songgen.data.manifest compare data/manifests/*.meta.json --out outputs/dataset_comparison.md
   ```
   Post the resulting `dataset_comparison.md` back so we can settle the target-style vs.
   motif-development dataset split with evidence.
5. **Keep the pilot exploratory** - do not merge it into `main` until the S5 gate has evidence.
6. Feasible training pools: 2,139 kept songs with all four roles, 5,761 with >=3 roles.

## Reproduction

```powershell
$env:PYTHONPATH = "src"
python -m songgen.data.manifest build --source starock --data data --out data/manifests --version v1
python -m songgen.data.manifest compare data/manifests/*.meta.json --out outputs/dataset_comparison.md
python -m pytest tests/test_manifest.py
```
