## Why

With long pieces (`component_paths`, b12 oracle 0.6796) the remaining loss is merging: about 2.4 predicted curves
per window against about 5.5 annotated. Of the merged annotated pairs on 20 val60 wells, 47% differ in ink colour
by more than 100 (RGB distance) and about half have the same colour (`scripts/analysis/merge_colours.py`).
A first colour gate on chain means failed (D7); this change makes colour robust.

## What Changes

- `wct.tracing.colour.ink_colour`: median of the darkest pixel within 2 px along a curve (skeletons and
  annotations sit off the ink).
- `agglomerate_by_colour`: a component's chains merge into colour groups, closest first, group colour the
  size-weighted mean; groups below `colour_min_px` merge unconditionally with their closest-coloured neighbour.
- Keys `component_paths_ink`, `colour_ink_paths_80`, `colour_agglo_60/100`, `colour_agglo_100_m1000/m3000`.

## Non-goals

Line style (dashed, dotted) and same-colour merges; tuning on test.

## Falsified by

No variant whose b12 interval against `component_paths` lies above zero.

## Cost

About 8 CPU-minutes per b12 oracle run; no GPU.
