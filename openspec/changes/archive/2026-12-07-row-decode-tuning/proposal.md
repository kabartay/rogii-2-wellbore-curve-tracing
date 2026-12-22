## Why

D24's RowNet curves are decoded with presence 0.5 and min_rows 8, values set before any classifier existed. With the
union classifier and twin suppression filtering afterwards, a lower presence or a lower min_rows may now pay: more
candidate curves (more recall) whose spurious ones the classifier drops. A higher min_rows may instead remove short
fragments the classifier cannot judge. Neither has been screened since D23.

## What Changes

- `scripts/analysis/decode_grid.sh`: stage 1 decodes `wct-rows-v1-mps-flip` b12 tracks over presence x min_rows
  (max_step 100, max_dx 6 fixed) and scores each unfiltered; stage 2 runs the full D24 pipeline (`union-runs` with
  the D20 mask run, `curve_classifier.py`, `union_screen.py`) on chosen points.
- No code default changes: the chosen values travel in the run's settings and in `decode-rows` arguments for test.

## Non-goals

Retraining RowNet; changing the mask pipeline; tuning max_dx or max_step (D23 screened max_step).

## Falsified by

No grid point's union with suppression beats D24 (b12 0.7847) by the D5 rule, with the setting chosen on the b12
wells outside val60.

## Cost

Local CPU only: stage 1 a few minutes per point; stage 2 about 1.5 h per point at 3 workers.
