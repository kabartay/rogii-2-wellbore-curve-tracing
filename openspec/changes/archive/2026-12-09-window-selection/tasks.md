## 1. Oracle

- [x] 1.1 `Curve.within_windows`, `spurious.curve_window_labels`, `scripts/analysis/window_oracle.py`. Verify: pytest (cuts at boundaries, vertices kept); `curve_windows` reproduces the cached labels of `union_ft_dx16__b12` (30 wells, 0 differ)
- [x] 1.2 Run on `union_ft_dx16__b12` at RowNet 0.25, mask 0.30, o 0.5. Verify: `kept` reproduces D33 (b12 0.7960); `compare` of `cut` against `never`. Done: kept 0.7960 reproduced; never 0.8163; cut 0.8409; cut - never +0.0246, CI [+0.0214, +0.0282]

## 2. Per-window classifier (only if 1.2 shows a clear margin)

- [x] 2.1 Features and labels per (kept curve, window), out of fold by well; cut at a threshold chosen outside val60. Verify: `compare` against `union_ft_dx16__b12__src_r025_m030` (D5). First run (sklearn directly): cut below 0.50, b12 0.8044, +0.0084, CI [+0.0045, +0.0125]; weighted +0.0107, CI [+0.0061, +0.0158]; part AUC 0.890 vs curve chance 0.816. Rerun through `BoostedCurveScorer.train` and `cut_curves` (the `select-submit` path) for the adopted numbers. Rerun: identical (cut below 0.50, b12 0.8044); ADOPTED (D34); model saved
- [x] 2.2 If adopted: the cut in `select-submit`, test zip, owner's go before upload. Verify: zip checked. Done: `union_ft_dx16__test__union_ft_dx16__b12_k025_o050_m030_w050.csv.zip`, 1,000 rows (3 empty), 9,212 curves, 83.6 M points, 276.4 MB, checked; owner's go 2026-12-09; submission 59601963, public 0.7585 (D33 0.7487)

## 3. Docs

- [x] 3.1 DESIGN entry either way; IDEAS K2b status. Done: D34, K2b
