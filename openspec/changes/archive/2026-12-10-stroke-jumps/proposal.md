## Why

D39: at the recall oracle, the paired curves lose 0.0284 of F on points more than 8 px from their annotated curve at
depths both trace (`offset_far`), the largest single loss term after the near offsets and coverage are split out.
Before a fix is chosen (owner, 2026-12-10: diagnose and fix stroke jumps on the CPU while R7 waits for Kaggle GPU
quota), it has to be known what those stretches are: a candidate that switched onto another annotated curve (a
crossing or a merge, fixable by splitting candidates at junctions and letting the selection choose the pieces) or one
that wanders onto no annotated curve; and whether another candidate of the pool traces the stroke the pair misses.

## What Changes

- `scripts/analysis/oracle_budget.py`: the window and pairing loop moves into `scored_windows`, reused by the new
  script; the budget's output is unchanged.
- `scripts/analysis/stroke_jumps.py`: on the cached oracle prediction, per pair, the predicted curve's runs of far
  points by length and by whether they lie on another annotated curve, and the share of the annotated curve's far
  points that another candidate of the pool covers.

## Non-goals

The fix itself; it gets its own change once the diagnosis says which one.

## Falsified by

The refactored budget differs from D39's numbers (score 0.8863, shape 0.0713, offset_far 0.0284).

## Cost

Local CPU, under an hour at 3 workers (the oracle prediction is cached).
