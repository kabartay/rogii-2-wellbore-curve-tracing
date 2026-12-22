## Why

Three RowNet improvements were large before selection and vanished after it: decode tuning (D25), wider joins (D29,
+0.0034 through the pipeline) and the fine-tuned network (D30: +0.0219 unfiltered, +0.0016 through the pipeline). The
union classifier and twin suppression look like the limit. Before more work on either side, measure how much a perfect
selection would gain on each candidate set.

## What Changes

- `scripts/analysis/oracle_select.py`: on a union run, the pipeline's own selection, the same with its wrong drops or
  wrong keeps undone, and two oracles (paired in any window; paired in most windows), each rescored with the official
  metric and stored for `compare`. Labels are the cached curve table's paired and unpaired windows.
- Run on D24's union (`union_flip_d20base__b12`, t 0.25 o 0.5) and D30's (`union_ft__b12`, t 0.20 o 0.5).

## Non-goals

A new classifier or selection rule; a submission.

## Falsified by

Not a decision change: the outcome is the headroom numbers, recorded in DESIGN either way.

## Cost

Local CPU only: five metric passes per run, about 30 min per run.
