## Why

D41 and D43: candidates merged across annotated curves cost about 0.045 at the recall oracle (far offsets 0.028 and
most of the covered misses). Splitting candidates where they meet another candidate could let a selection pick the
right pieces, but the pipeline would need its classifiers retrained on the split pool, a day or more. Owner,
2026-12-10: measure the ceiling first.

## What Changes

- `wct/tracing/shared_cut.py`: `split_at_shared` cuts every candidate where a stretch it shares with another
  candidate (at least `min_run` px within `tol` px) begins or ends; pieces under `min_len` px are dropped.
- `scripts/analysis/split_oracle.py`: the cached pool plus its pieces, the recall oracle rebuilt on it (D37's
  labelling and cut), scored by the metric, stored for `compare`.

## Non-goals

Retraining the pipeline on the split pool; that follows only if the ceiling rises clearly.

## Falsified by

The split pool's oracle does not exceed D37's 0.8863 on b12.

## Cost

Local CPU, under an hour at 3 workers.
