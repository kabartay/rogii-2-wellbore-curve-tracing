## Why

The mask-and-trace pipeline has stopped moving. More training wells, a second seed and map averaging all leave b12
at or below D20's 0.7038 (D21, D22). Its loss budget puts the ceiling at about 0.85 even with no spurious and no
missed curves. Missed curves (1.54 per window) come from tracing a one-channel map: where two curves share a
stroke, the map holds one line. Top teams score above 0.8 with methods of their own; there are no public notebooks.

Annotated curves are nearly functions of depth: 97.6% of annotated rows hold one x within 8 px (120 b12 wells).
Rebuilding the annotation from one x per sampled row scores 0.9954 on val60 at a 2-row stride, 0.9803 at 4 rows,
0.9264 at 8 rows and 0.7312 at 16 rows (`scripts/analysis/row_oracle.py`). A square crop holds 2 curves at the
median, 11 at the 90th percentile and 22 at most.

## What Changes

- `wct.domain.rows`: curve <-> one x per sampled row (targets and decoding).
- `RowNet` (`wct/models/rownet.py`): a U-Net trunk; K = 32 learned curve slots refined by a small transformer
  decoder over the deepest features; for each slot and output row, a softmax over the row's columns plus "absent".
  Input: a crop of the scan scaled to 1,024 px wide, 512 scaled rows tall; output rows and columns at stride 2.
- Training: Hungarian matching of slots to the crop's annotated curves (cost: mean row cross-entropy); matched
  slots learn the curve's column per row (two-bin soft target for sub-bin x) and its absent rows; unmatched slots
  learn "absent". Columns outside the zone are free, since curves there are real but not annotated.
- Decoding: crops overlap by 128 scaled rows; slot tracks of consecutive crops are linked by their x agreement in
  the overlap; linked tracks become one curve.
- Kernel mode `rownet`: crops from b01-b11 cut to a disk memmap, training, per-well slot tracks of b12 and test as
  outputs. Local decoding and scoring on b12; `select-submit`-style submission from the decoded curves.

## Non-goals

Replacing the mask pipeline before the new one beats it on b12; curve types; the classifier on top (later).

## Falsified by

The kernel's b12 decoded score not above D20 (0.7038) by the D5 rule, after decoding is tuned outside val60.

## Cost

Local: code, tests, an MPS smoke run on a few b12 wells (not a result). Kaggle: one GPU kernel per version,
about 4-6 GPU h (owner's go for each push). Days left: 15 (deadline 2026-12-20).
