## Why

RowNet columns are bins of a stride-2 output on crops resampled to 1,024 px wide, so a decoded point can sit a few
native pixels off the printed line. Curve-PQ pairs windows by point distance, so points off the ink lower pair F
even where the curve is found. IDEAS R5: move each point onto its curve's own ink. No GPU is needed.

## What Changes

- `wct/tracing/snap.py`: `snap_points` moves each point's x, on its own row, to the centre of the nearest run of
  pixels of the curve's ink colour (RGB distance 80) within a window; points without such a pixel stay.
  `snap_curve` measures the colour with `ink_colour`.
- `scripts/analysis/snap_screen.py`: D24's selection (same out-of-fold chances, threshold 0.25, overlap 0.5)
  rescored unsnapped and snapped with windows 2 / 4 / 8 px, on RowNet curves only or on all; the variant is chosen
  on the b12 wells outside val60.

## Non-goals

Moving points along y; re-tracing gaps; changing which curves are kept.

## Falsified by

No variant beats D24 (b12 0.7847) by the D5 rule.

## Cost

Local CPU only: one pass over the 415 b12 scans (about as long as the classifier's feature pass) plus seven metric
rescorings.
