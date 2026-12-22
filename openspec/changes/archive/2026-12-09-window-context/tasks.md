## 1. Features

- [x] 1.1 `RowCurve` row presence; `wct.tracing.window_features` evidence, density and stacking features. Verify: pytest (new tests); a stored RowNet run's curves decode unchanged (`decode-rows` encodings equal for 20 b12 wells). Done: 172 tests pass (4 new); 20 wells, 671 curves: 0 wells differ, 0 curves without row presence
- [x] 1.2 `scripts/analysis/window_context.py`: D34's cached part table plus context features, cached in `runs/<run>/window_context_r025_m030.npz`. Verify: the D34 variant reproduces b12 0.8044 at a cut of 0.50. Done: 0.8044, `compare` 0 wells differ

## 2. Screen

- [x] 2.1 Run on `union_ft_dx16__b12` at RowNet 0.25, mask 0.30, o 0.5; variants D34, +evidence+density, +stacking; threshold chosen outside val60. Verify: `python -m wct compare` against `union_ft_dx16__b12__wc_t050` (D5). Done (5,758 s): part AUC D34 0.8905, ctx 0.9002, d34_stack 0.8917, ctx_stack 0.8973; ctx (cut 0.45) +0.0010, CI [-0.0016, +0.0034]; d34_stack (0.45) +0.0008, CI [-0.0010, +0.0024]; ctx_stack (0.30) +0.0006, CI [-0.0019, +0.0031]. NOT ADOPTED

## 3. Adoption (only if 2.1 passes D5)

- [x] 3.1 `WindowCut` port with candidates; `BoostedWindowCut` context features and stages; `select-submit`; tests. Verify: gates; `select-submit` on b12 reproduces the screen's per-well scores. Not done: 2.1 failed D5
- [x] 3.2 Test zip; the owner's go before upload. Verify: zip checked. Not done: 2.1 failed D5

## 4. Docs

- [x] 4.1 DESIGN D35 either way; IDEAS K2c status. Done: D35 NOT ADOPTED, K2c
