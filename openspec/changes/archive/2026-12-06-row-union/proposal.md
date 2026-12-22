## Why

RowNet (D23) and the mask pipeline (D20) win on different wells: before any selection, RowNet was better on 233 b12
wells and worse on 178, with the plain mean level (+0.0017). Each pipeline keeps its curves with its own classifier,
so a curve that only one of them finds is lost when that pipeline is not the one submitted. The union of both curve
sets, selected by one classifier, can keep the better curve of each annotated curve. The catch is duplicates: when
both pipelines draw the same curve, the metric pairs one and leaves the other spurious (0.5 in the denominator), so
the classifier must know where a curve has a twin from the other source.

## What Changes

- `wct.tracing.union_features`: per-curve source features (`UNION_FEATURE_NAMES`): from RowNet or not; the share of
  the curve's samples within 4 px of any curve of the other source; the same for other-source curves longer than it;
  the largest share covered by a single other-source curve.
- `RowTrackTable.lookup`: index of each curve among the decoded RowNet curves, -1 if absent; `features` keeps
  raising for an absent curve.
- `wct.adapters.union.UnionCurveTable`: decoder features for RowNet curves (NaN for mask curves, which the boosted
  trees handle), followed by the source features. `curve_table_from_settings` builds the table of any stored run
  (mask, RowNet or union), used by `select-submit` and `curve_classifier.py` alike.
- `python -m wct union-runs <rownet run> <other run>`: stores a run whose wells hold the RowNet curves followed by
  the other run's curves (at most 300 per well, the longest, as each tracer caps its own); settings name both
  parts and carry the RowNet decoding. On b12, 26 of 415 wells exceed 300 together.
- Screen on b12 (flip RowNet `s100` + D20's unfiltered base), threshold outside val60, compare against D23.

## Non-goals

New tracers or networks; non-maximum suppression between twins (a later step if the classifier leaves twins); the
union of more than two runs.

## Falsified by

The out-of-fold b12 interval of the classified union against D23's classified flip run (0.7613) not above zero
(D5); the test-weighted delta is reported beside it.

## Cost

Local only: code and tests, features for about 30k b12 curves (about 15 min on 3 processes), out-of-fold training,
rescoring; a test union and selection if adopted (one submission, owner's go).
