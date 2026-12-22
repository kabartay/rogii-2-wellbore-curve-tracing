## 1. Features

- [x] 1.1 `rival_features` in `wct.tracing.window_features`. Verify: pytest (new test). Done; also `spurious.curve_window_matches` (labels derived from it: 8 wells, 4,860 curve-windows, 0 differ)
- [x] 1.2 `scripts/analysis/window_add.py`: D34's out-of-fold output, the dropped candidates' part table with labels, cached in `runs/<run>/window_add_r025_m030.npz`. Verify: adding nothing reproduces D34 (b12 0.8044). Done: 0.8044

## 2. Screen

- [x] 2.1 Run on `union_ft_dx16__b12` at RowNet 0.25, mask 0.30, o 0.5, D34 cut 0.50; threshold chosen outside val60. Verify: `python -m wct compare` against `union_ft_dx16__b12__wc_t050` (D5). First labels: best 0.8033 (0.80), every threshold below D34. New-recall labels (`--labels new`): add from 0.40, b12 0.8134, +0.0090, CI [+0.0061, +0.0121]; weighted +0.0126, CI [+0.0083, +0.0175]. ADOPTED (D38)

## 3. Adoption (only if 2.1 passes D5)

- [x] 3.1 `WindowAdd` port and adapter after `WindowCut`; `select-submit` options; tests. Verify: gates; `select-submit` path reproduces the screen on b12. Done: `BoostedWindowAdd`, `select-submit --add-model --add-keep`; `scripts/analysis/window_add_check.py` (SelectJob from scans vs the screen's assembly, full models): 20 wells, 0 differ; 176 tests pass
- [x] 3.2 Test zip; the owner's go before upload. Verify: zip checked. Done: 1,000 rows (1 empty), 14,288 curve parts, 294.7 MB, checked; owner's go; public 0.7780 (submission 59645217; D34 0.7585)

## 4. Docs

- [x] 4.1 DESIGN entry either way; IDEAS K3 status. Done: D38, section 5, IDEAS K3
