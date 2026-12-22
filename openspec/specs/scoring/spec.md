# scoring Specification

## Purpose
TBD - created by archiving change establish-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Official metric
Scores SHALL come from the competition's own `metric.py` with its default 1,600-row windows. Where its embedded kernel does not load, a kernel compiled from the published `metric_native.rs` SHALL be used only if the metric's own `_native_selftest()` passes; otherwise the pure-Python path is used or the adapter raises `MetricError`.

#### Scenario: Annotation against itself
- **WHEN** the annotation of every b12 well that can be submitted is scored against itself
- **THEN** every scored well gets 1.0

#### Scenario: Rejected prediction
- **WHEN** a prediction has more than 300 curves
- **THEN** a `MetricError` carries the metric's own message

### Requirement: Submission limits
Before scoring or writing, a well's predicted curves SHALL be cut to the 300 longest (keeping their order); a well that still breaks the point, coordinate or piece-length limit SHALL raise `SubmissionError` naming the well.

#### Scenario: Too many curves
- **WHEN** a tracer returns 301 curves for a well
- **THEN** the shortest one is dropped and 300 are scored

### Requirement: Paired comparison
Comparisons SHALL pair wells scored by both runs, report the mean per-well delta with a 2,000-resample percentile bootstrap 95% interval, and count wells won and lost.

#### Scenario: Consistent gain
- **WHEN** run A beats run B on every common well
- **THEN** the interval lies above zero and every well counts as a win
