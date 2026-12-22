## 1. Code

- [x] 1.1 Source indices in `source_features` / `twin_cover`, `RowSources`, `UnionCurveTable` on it,
  `union-runs --extra-rownet`, call sites. Verify: `.venv/bin/python -m pytest -q` (new tests in
  `tests/tracing/test_union_features.py`, `tests/adapters/test_row_tracks.py`, `tests/application/test_union.py`).
- [x] 1.2 Two-source union unchanged. Verify: features of 20 `union_ft_dx16__b12` wells (2,368 curves) rebuilt with
  the new code equal `runs/union_ft_dx16__b12/curve_table.npz` exactly.

## 2. Screen on b12

- [x] 2.1 `union-runs <v1-ft dx16 b12> <mask b12> --extra-rownet <R7 dx16 b12> --name union3_dx16__b12`, then
  `curve_classifier.py`, `source_thresholds.py`, `window_classifier.py`, `window_add.py --labels new --save`.
  Verify: `python -m wct compare <final stored run> union_ft_dx16__b12__wan_t040`. 2026-12-12: `union3_dx16__b12__wan_t030` 0.7993 vs D38 0.8134, -0.0141, CI [-0.0202, -0.0082]: NOT ADOPTED (D47).

## 3. Docs

- [x] 3.1 DESIGN entry; test zip only if b12 wins (submission on the owner's go). D47 written; b12 lost, no test zip.
