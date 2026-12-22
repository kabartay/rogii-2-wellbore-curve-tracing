## Why

D41: 79% of the recall oracle's far-offset points (offset_far 0.0284) lie on another annotated curve; a candidate
runs along a neighbour's stroke for a stretch. Twin suppression removes whole curves only above 0.5 overlap, so
partial twins stay in D38's output, and their shared stretch lowers the precision of the curve the metric does not
pair with that stroke (owner, 2026-12-10: partial twin cut, recommended over split and splice).

## What Changes

- `wct/tracing/shared_cut.py`: `cut_shared_stretches` cuts, from each curve, likeliest first, the stretches of at
  least `min_run` px that lie within `tol` px of an already kept curve.
- `scripts/analysis/twin_cut.py`: D38's b12 output rebuilt as per-window pieces with their chances, the cut applied
  per window for ranks (`part`, `output_first`), tol (4, 6) and min_run (20, 50, 100), chosen on tune, stored for
  `compare`.
- Wiring into `select-submit` only if adopted.

## Non-goals

Splicing pieces from dropped candidates; retraining any classifier.

## Falsified by

The rebuilt pieces without the cut do not reproduce D38's b12 0.8134.

## Cost

Local CPU: selection about 15-25 min, then 13 rescorings with per-well memo; about 1 h at 3 workers.
