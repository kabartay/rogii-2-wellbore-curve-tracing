## Why

Merges are the largest remaining loss (1.63 per window on network maps, 1.66 with perfect pixels). Merged pairs
touch (median smallest distance 0.1 px) and in 46% half the missed curve lies within 4 px of the other
(`scripts/analysis/merge_geometry.py`). A rendered example (val60 well with five curves inside one 10 px band:
red, blue, grey dashed, green dotted, black solid) shows why: the mask is one stroke whose skeleton is a chain of
bubbles, so no skeleton rule separates the curves (D12, D14, D15), but the scan still shows each ink.

## What Changes

- `wct.tracing.layers`: `colour_bins` (12 hue bins for saturated pixels, one for black), `LayerTracer` wrapping any
  tracer: for each curve, scan rows across it; every other colour present along at least 30% of the curve and over
  1,000 px becomes an extra curve on that ink's pixels, unless a curve or layer of that colour already covers it.
- `JunctionConfig.split_shared_strokes` (kept, off by default): split a group at clean Y-stroke-Y patterns.
- Keys `colour_agglo_100_m1000_cl`, `colour_agglo_100_m1000_f3000_p200_cl`, setting variants `_cl_*`,
  `colour_agglo_100_m1000_ss{500,2000}`.

## Non-goals

Curve-identity networks (IDEAS N4, N5); line style within one colour.

## Falsified by

No b12 interval above zero on network maps against `colour_agglo_100_m1000_f3000_p200`.

## Cost

About 15 s per well of tracing (scan sampling along every curve); no GPU.
