## Why

RowNet (`row-curves`, IDEAS N4) decodes every slot track that clears a presence threshold into a curve; the decoder
keeps curves by two hand thresholds (`--presence`, `--min-rows`). The mask pipeline gained +0.0141 on b12 out of
fold when a classifier replaced its hand thresholds (D20), because the metric itself says which curves are worth
submitting (keep a curve when q * F > S / 2). RowNet curves carry a signal the mask pipeline's curves lack: the
network's own presence on every row, and how many crops their chain of joined tracks spans.

## What Changes

- `wct.tracing.row_stitch.RowCurve`: also the 10th percentile and minimum presence, the crops the chain spans and
  the rows from its first to its last present row. Decoded curves are unchanged.
- `wct.tracing.row_features`: 8 decoder features (`ROW_FEATURE_NAMES`).
- `wct.adapters.row_tracks.RowTrackTable`: finds a stored RowNet curve's decoder features by re-decoding the well's
  tracks with the run's settings and matching curves by their submission encoding; `row_table_from_settings`.
  `decode-rows` decodes through the same table, so the two cannot drift.
- `wct.application.selection.JoinedCurveTable`: several tables' columns side by side.
- `BoostedCurveScorer` trains on, and checks at load, a named column set (default `FEATURE_NAMES`).
- `decode-rows --set test` also stores its curves as a run; `select-submit` on a RowNet run uses the scan and map
  features plus the decoder features.
- `scripts/analysis/curve_classifier.py` recognises a RowNet run and screens it the same way (out of fold, threshold
  chosen outside val60, compare, a model on all b12).

## Non-goals

Retraining RowNet; mixing RowNet and mask curves (a later change); per-window selection.

## Falsified by

The out-of-fold b12 interval of classified RowNet curves against the plain decoded RowNet run, and against D20,
not above zero (D5); or a negative test-weighted delta.

## Cost

Local only: code and tests (done before the kernel finishes), then one feature pass over 415 b12 wells (scan, map
and tracks; about 10 min on 3 workers by D20's timing) and 9 metric rescorings.
