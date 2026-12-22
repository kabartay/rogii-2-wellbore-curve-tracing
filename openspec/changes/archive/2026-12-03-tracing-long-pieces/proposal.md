## Why

With perfect pixels (the annotation masks) the host baseline's tracer keeps 0.6101 on b12. Every point lost there
is lost by linking alone, before any network error. The per-window breakdown (1.93 pairs, 2.47 missed, 0.33
spurious) says annotated curves go unmatched; the change finds out why and fixes the cause.

## What Changes

- `SkeletonGraph` gains its edge list, path-ordered chains and junction clusters (baseline output unchanged).
- `JunctionTracer` with options: pair chain ends through junctions by straight continuation (`junction`), split
  only at confident four-ended crossings (`junction_x`), join each curve's chains through its junctions into long
  pieces (`junction_xp`, `component_paths`), join chains only when colours are close (`colour_paths_40/80`).
- `GapLinker`: the baseline's vertical gap linking as a reusable component that returns ordered tracks.
- `scripts/analysis/miss_causes.py`: classifies every unmatched annotated curve per window (uncovered, merged,
  fragmented, low precision) with the metric's own geometry.

## Non-goals

Network changes; tuning thresholds on b12.

## Falsified by

No variant whose b12 interval against `baseline` lies above zero.

## Cost

About 7 CPU-minutes per b12 oracle run on 4 workers; no GPU.
