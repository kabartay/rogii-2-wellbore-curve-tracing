## Why

Colour layers (D16) gained +0.0289 on b12 but +0.0057 on the public leaderboard, about five public-sample standard
deviations (0.0045 for a paired delta over 300 wells) below expectation. b12 and test do not differ in annotation
overlap (overlap share 0.264 on b12, 0.22-0.32 on b01-b11; `scripts/analysis/annotation_overlap.py`) or in our
curve counts (adversarial AUC 0.60; `scripts/analysis/test_shift.py`). They differ in how scans are stored: test has
57% RGB, 18% palette and 19% bilevel TIFFs against 79%, 6% and 7.5% on b12. On b12 the layers gain +0.038 on RGB
scans and lose 0.034 on palette scans (25 wells; D17 settings lose 0.045), so b12 overstates their test gain.

## What Changes

- `wct.domain.scan.ScanKind` (RGB, RGBA, palette, bilevel, grey, other) and `Tracer.trace(prob, image, kind)`;
  `ImageSource.kind` (TIFF header only); `TraceJob` passes it. Existing tracers ignore it, so their runs stay valid.
- `LayerConfig.skip_palette`: no layers on palette scans; key `colour_agglo_100_m1000_f3000_p200_cl_hw9_nb_np`.
- Validation (D19): `wct.domain.stats.kind_weights` gives b12 the test set's mix of scan kinds;
  `python -m wct compare` reports the plain and the test-weighted paired comparison.

## Non-goals

Recolouring palette scans; per-kind tuning of other tracers; tuning on the public leaderboard.

## Falsified by

The new key's b12 interval against D17 not above zero, or a non-palette well whose score changes (the change must
touch palette wells only).

## Cost

One b12 tracing run (about 35 minutes on 3 workers); header reads of 1,415 scans; no GPU.
