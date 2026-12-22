## Why

On the network's batch-12 maps (`wct-full` v1) the reference tracer scores 0.6058 against 0.7704 on the mask
oracle. Per window (100 b12 wells, `scripts/analysis/miss_causes.py`) the matched curves barely change (3.30 vs
3.47) and merges are the same (1.65 vs 1.66); the loss is spurious curves, 1.71 per window against 0.41. Unpaired
curves are short (median 900 px against 11,000 px for paired ones) and faint on the map (median mean probability
218 against 243; `scripts/analysis/spurious.py`).

## What Changes

- `wct.tracing.filters`: `curve_mean_probability` and `FilteredTracer`, which wraps any tracer and drops whole
  curves under a minimum length or a minimum mean probability (`CurveFilterConfig`).
- `scripts/analysis/filter_screen.py`: applies the filter to a stored run and rescores, tuning on the b12 wells
  outside val60 and reporting val60 as held out.
- A registry key for the chosen thresholds on top of `colour_agglo_100_m1000`.

## Non-goals

Retraining the network; per-curve classifiers; tuning on the public leaderboard.

## Falsified by

No threshold pair whose b12 interval against `colour_agglo_100_m1000` on the same maps lies above zero, or a
held-out val60 gain below zero.

## Cost

Screen: one read of 415 maps plus 48 metric runs (about 30 CPU-minutes); no GPU.
