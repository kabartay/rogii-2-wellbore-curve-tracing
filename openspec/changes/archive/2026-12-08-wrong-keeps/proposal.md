## Why

D31: on D30's union the pipeline keeps 2,024 curves the metric never pairs, and removing them would lift b12 from
0.7863 to 0.8122. A classifier change needs to know what these wrong keeps have in common (IDEAS K1).

## What Changes

- `oracle_select.pipeline_selection`: the pipeline's selection as a shared function (no change to the script's
  output).
- `scripts/analysis/wrong_keeps.py`: among kept curves, wrong-keep counts and shares by source, scan kind, chance,
  length, largest twin cover with another kept curve and scored windows entered; per-feature AUC of wrong against
  right keeps; how the gain of removing them spreads over wells and scan kinds.

## Non-goals

The classifier change itself (IDEAS K2).

## Falsified by

Not a decision change: the outcome is the diagnosis, recorded in DESIGN either way.

## Cost

Local CPU only, a few minutes per run.
