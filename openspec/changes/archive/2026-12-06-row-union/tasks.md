## 1. Code

- [x] 1.1 `union_features`, `RowTrackTable.lookup`, `UnionCurveTable`, `curve_table_from_settings`, `union-runs`, classifier script and `select-submit` through the shared factory. Verify: `pytest -q`; ruff, mypy; the D23 flip classifier screen reproduces its cached result through the factory. Done 2026-12-06: 125 passed; features through the factory equal the cached flip-run table on 5 b12 wells (32 columns)

## 2. Screen

- [x] 2.1 `union-runs rownet_p050_dx6_r8_s100__wct-rows-v1-mps-flip-tracks_b12__b12 colour_agglo_100_m1000_cl_hw9_nb_np__wct-full-prob_b12__b12`, then `curve_classifier.py <union run> runs/kernels/wct-full/prob_b12 rownet_p050_dx6_r8_s100__wct-rows-v1-mps-flip-tracks_b12__b12__clf030`. Verify: `compare` against D23 (plain and weighted; D5). Result 2026-12-06: union 106.3 curves per well, unfiltered b12 0.4997; 44,134 curves (paired curve-windows 69,542, unpaired 92,381); OOF mean P on mostly paired 0.533 (flip RowNet alone 0.77), mostly unpaired 0.117. Chosen P >= 0.35: b12 0.7530, tune 0.7506, val60 0.7666; against D23 -0.0084, 95% CI [-0.0202, +0.0041], better 115, worse 212. NOT ADOPTED as is: twins share labels at random, so per-curve thresholds cannot keep exactly one
- [x] 2.2 Twin suppression on the OOF chances: keep curves in falling P from the threshold, drop a curve when an already kept other-source curve covers it (or it covers that curve) by at least a share o; grid t 0.30 / 0.35 / 0.40 x o 1.0 (off) / 0.7 / 0.5 / 0.3, chosen outside val60. Verify: `compare` of the chosen run against D23 (plain and weighted; D5). Result 2026-12-06 (scratch screen, then `scripts/analysis/union_screen.py` through `suppress_twins` / `twin_cover_from_settings`, which reproduced t 0.30 exactly: o 0.5 0.7840, o 0.7 0.7805): t 0.20 / 0.25 / 0.30 at o 0.5: b12 0.7819 / 0.7847 / 0.7840 (tune 0.7803 / 0.7830 / 0.7821); o 0.7 always lower; o 0.3 (scratch) 0.7830 at t 0.30; t 0.35, 0.40 lower. Chosen t 0.25, o 0.5: b12 0.7847, val60 0.7952; against D23 +0.0234, 95% CI [+0.0129, +0.0351], better 155, worse 134; weighted +0.0226 [+0.0099, +0.0375]. ADOPTED (D5)

## 3. Submission

- [x] 3.1 If adopted: union of the flip RowNet test run and `colour_agglo_100_m1000_cl_hw9_nb_np__wct-full-prob_test__test`, `select-submit` with the union model (owner's go before upload). Verify: zip checked. Done 2026-12-06: `select-submit --keep 0.25 --twin-overlap 0.5`, 11,936 of 116,217 curves, 2 wells empty, 297.9 MB, checked; submission 59456864, public 0.7341 (D23 0.6999)

## 4. Docs

- [x] 4.1 DESIGN entry, IDEAS R4 status, tracing spec. Done 2026-12-06: DESIGN D24 and submission row, IDEAS R4 ADOPTED, spec delta adds twin suppression
