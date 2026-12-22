## Why

D32: among kept curves, 63.6% of mask curves and 24.8% of RowNet curves are never paired, and the chances are
calibrated, so one global threshold cannot remove the mask wrong keeps without also dropping right RowNet keeps
(IDEAS K2a).

## What Changes

- `scripts/analysis/source_thresholds.py`: per-source chance thresholds (RowNet 0.10-0.30, mask 0.20-0.60), then the
  pipeline's twin suppression; every pair rescored with the official metric, chosen outside val60.
- Run on D30's union (`union_ft__b12`) and D24's (`union_flip_d20base__b12`), overlap 0.5.
- If a pair passes D5 against D24: per-source thresholds in `select-submit`, then a submission (owner's go first).

## Non-goals

A new classifier or features; window-aware selection (K2b).

## Falsified by

No pair beats D24 (b12 0.7847) by the D5 rule.

## Cost

Local CPU only: 35 grid points per run, wells whose kept set is unchanged are not rescored; about 1 h per run.
