## Why

Every later decision needs one trustworthy answer to "is tracer or model A better than B on wells we have not
trained on?": the official metric, fast on the Mac, a fixed validation set, a paired decision rule, and a
reference tracer. Separating linking from pixels also needs a way to trace perfect pixels: the annotation mask.

## What Changes

- `wct` package in four layers plus `tracing`; domain numpy-only; architecture test.
- Curves, zones, submission limits and the compact JSON form as domain types, with tests.
- The official `metric.py` behind a `Scorer` port; its kernel compiled locally from `metric_native.rs` and
  accepted only if the metric's self-test passes.
- Well sets `b01` ... `b12` and `val60` (the host baseline's 60-well sample of b12).
- Resumable runs (`runs/<run>/`), paired bootstrap comparison, CLI (`doctor`, `build-native-metric`,
  `check-metric`, `evaluate`, `compare`).
- `baseline` tracer: the host notebook's skeleton-and-link post-processing, ported step for step.
- Mask oracle: the `baseline` tracer on annotation masks of `val60` and `b12`.

## Non-goals

Networks and Kaggle kernels (`kaggle-gpu-segmentation`); better tracers (next change); submissions.

## Falsified by

An annotation self-score below 1.0 on any scorable b12 well, or a native-kernel score that differs from the
pure-Python metric.

## Cost

Download of b12 scans and masks (5.6 GB) and the csv files (5 GB); mask oracle on b12 about 415 wells x a few
seconds on 4 workers (ESTIMATED under 15 minutes).
