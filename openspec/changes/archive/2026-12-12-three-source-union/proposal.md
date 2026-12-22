## Why

D46: R7 (`wct-rows-v2-wide`) is weaker than the fine-tuned v1 (raw decode -0.0175 on b12), but a second network of
similar strength may trace curves the first misses, and recall is where D37 left the most room (oracle 0.8863 vs
D38 0.8134). Both networks' b12 tracks exist, so pooling them costs CPU only. Owner, 2026-12-12: run the three-source
union.

## What Changes

- `wct/tracing/union_features.py`: `source_features` and `twin_cover` take a source index per curve (`MASK_SOURCE` -1
  for mask curves, k for the k-th RowNet decoding) instead of a RowNet flag; curves of different sources are twins.
- `wct/adapters/row_tracks.py`: `RowSources` matches a well's curves against several RowNet decodings (first holder
  wins); `row_sources_from_settings` reads `rownet` and `rownet_extra` of a union run.
- `wct/adapters/curve_tables.py`: `UnionCurveTable` on `RowSources`; with several decodings the column
  `src_rownet_index` follows the source features. With one decoding the columns and values are unchanged.
- `python -m wct union-runs ... --extra-rownet RUN` (repeatable) stores `rownet_extra`; `union_wells` joins any
  number of runs.
- `select-submit`'s addition step and the window scripts read the decodings through `RowSources`.

## Non-goals

Merging the two networks' tracks before decoding (R10, D27: fragments curves); new features beyond the source index.

## Falsified by

The D38 pipeline rebuilt on the three-source union does not beat D38 on b12 (D5).

## Cost

Local CPU: union and the three classifiers, about 2.5 h at 3 workers; test inference of R7 (about 80 min on MPS)
only if b12 wins.
