# Competition

Source: the competition pages fetched with `kaggle competitions pages list --content --format json
rogii-2-wellbore-curve-tracing` on 2026-12-02 into `refs/pages/` (not in git), the competition files
`AGENTS.md`, `metric.py` and `metric_native.rs`, the host baseline notebook
(`asimandia/rogii-baseline-unet-2gpu-local`, read as text) and the discussion forum on 2026-12-02.

## Task

Each well is one scanned well log: a TIFF about 1,100-1,700 px wide and up to more than 100,000 px tall, with
several tracks side by side, a printed grid, depth marks, text, fills, lithology patterns and photographs. Every
track holds a few curves (solid, dashed, dotted; different colours) that cross and sometimes run off the track and
come back. The submission returns, for every test well, the **curves traced as polylines**.

Sponsor: ROGII (Houston). Community competition, USD 10,001: 1st USD 3,001, 2nd-8th USD 1,000 each.

## Metric: Curve-PQ

Per well and per **1,600-row window** (aligned to multiples of 1,600):

1. Predicted and annotated curves are resampled every 1 px and clipped to the well's **evaluation zone** (a list
   of rectangles, bounds inclusive). Runs shorter than 50 px inside the zone are dropped.
2. For a predicted curve p and an annotated curve g: precision = share of p within **4 px** of g, recall = share
   of g within 4 px of p, F = their harmonic mean.
3. One-to-one matching maximising the sum of F (Hungarian); a pair counts only if F >= 0.5.
4. S = sum F / (pairs + 0.5 missed + 0.5 spurious).

A well scores the mean over its windows that hold an annotated curve; the leaderboard is the mean over wells.
Wells with no annotated curve in the zone are not scored; a well missing from the file scores 0. Predictions
outside the zone are ignored. Because matching is per window, consecutive pieces of one curve cost nothing;
what costs is two predicted curves on one annotated curve, one predicted curve over two annotated ones, and
predicted curves inside the zone that match nothing (spurious).

The hosts: "almost all of the lost score is fragmentation and merging, not pixel accuracy".

## Annotation

- `zone` = the tracks in which the annotator traced at least one curve, limited to the annotated depth range.
  Labels are complete only inside the zone. **The test zones are hidden**: they are part of the solution.
- Annotators did not trace every curve in the zone; an untraced real curve that we trace there counts as
  spurious. So the model must learn which curves annotators trace, not only where curves are.
- `null` inside a curve is a gap; masks are drawn from the polylines and carry no curve identity.
- Annotation errors exist (forum 2026-11-18: a trace that does not follow its curve; the hosts confirmed).

## Test set

1,000 wells (`test_images_01/`, `test_images_02/`), public 30% (300), private 70% (700). Split by groups of
related scans: no near-duplicate of a test scan is in train.

## Submission

- File upload: `id,curves` csv, or a zip with one csv (about 3.5 times smaller; a full csv is hundreds of MB).
  Notebooks (Code tab) are disabled; kernels use the hosts' public datasets
  `asimandia/rogii-wellbore-train` and `asimandia/rogii-wellbore-test` (same files, same licence).
- Limits per well: 300 curves, 5,000,000 points, |coordinate| <= 1,000,000, every piece <= 2,000,000 px long
  (checked per part of a curve). Whole-number coordinates. Every id of `sample_submission.csv` exactly once.
- 5 submissions a day, 2 final picks. Teams up to 5; mergers allowed.

## Timeline

Final submission deadline 2026-12-20 23:00 UTC (`kaggle competitions list`, 2026-12-02). The pages fetched do
not include the Timeline page, so entry and merger deadlines are not recorded here; we have entered.

## Rules that shape the work

- Data: non-commercial use only (competition, forums, academic research, education); no redistribution.
- External data and tools: allowed if public and free to all participants (or reasonably priced).
- No hand-labelling of the test set, no outsourced labelling, labels only from a model; self-training on the test
  images is allowed. No probing of the hidden annotation via the leaderboard.
- Winners license their submission and code under an OSI licence that does not limit commercial use, and hand
  the organisers code that reproduces the winning submission completely (data preparation, training, inference,
  post-processing, fixed seeds, environment). Publishing is not required. This repository is Apache-2.0.
- Age: under-18 participants are eligible with parental consent (host, forum 2026-11-22).

## Field (2026-12-02)

243 teams. Public LB 1st 0.9029, 10th 0.8883, 20th 0.8730. Host baseline: about 0.42 public (notebook text) and
0.44 on `val60` (Description page), trained on batch 1 only.

## Field (2026-12-03)

259 teams (leaderboard download, 2026-12-03 about 09:00 UTC). Public LB 1st 0.9029, 10th 0.8886, 25th 0.8634,
50th 0.8115, 100th 0.704; 200 teams at or above the host's 0.44. Ours: 0.6263, rank 140 (DESIGN section 5).

## Field (2026-12-20)

696 teams (leaderboard download, 2026-12-20 09:03 UTC). Public LB 1st 0.9192, 10th 0.912, 50th 0.8919, 100th 0.868.
Ours: 0.8547 (D53), rank 152 (DESIGN section 5).
