## Why

On b12 network maps the best tracer (D17) leaves 0.84 unpaired (spurious) curves per 1,600-row window; removing
exactly those would lift b12 from 0.6870 to 0.7529 (`scripts/analysis/loss_budget.py`). The D11 filter (length and
mean probability thresholds) and the colour-layer rules decide by hand which curves to submit. The metric itself
says which curves are worth submitting: adding a curve always adds 0.5 to a window's denominator, so a curve with
chance q of being paired at score F helps when q * F > S / 2 (about q > 0.4 here).

## What Changes

- `wct.tracing.curve_features`: 24 per-curve features (geometry, probability along the curve, ink colour and
  coverage, overlap with the well's other curves, well size, scan kind).
- Ports `CurveTable`, `CurveScorer`; use case `wct.application.selection` (`SelectJob`, `select_curves`); adapter
  `wct.adapters.curve_model` (`BoostedCurveScorer`: histogram gradient boosting, each curve weighted by its paired
  and unpaired windows; `ScanCurveTable`).
- `scripts/analysis/curve_classifier.py`: features and window labels of a b12 run, out-of-fold chances (5 folds by
  well), rescoring per threshold (chosen outside val60, val60 held out), a model trained on all wells.
- `python -m wct select-submit`: applies a model to a traced test run and writes a checked submission.
- Dependency: scikit-learn (adapters and scripts only; the Kaggle kernel does not import it).

## Non-goals

Per-window selection; retraining the network; tuning on the public leaderboard.

## Falsified by

An out-of-fold b12 interval against the current best that is not above zero, or a negative test-weighted delta
(D19).

## Cost

Features for 415 b12 wells (about 20 CPU-minutes) and 1,000 test wells; no GPU.
