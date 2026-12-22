## 1. Code

- [x] 1.1 Decoder statistics on `RowCurve`, `row_features`, `RowTrackTable`, `JoinedCurveTable`, named scorer columns, CLI, screen script. Verify: `pytest -q` (107 passed); `row_roundtrip.py val60` still 0.9826
- [x] 1.2 Screen on the tuned b12 RowNet run (after `row-curves` 3.3). Verify: `curve_classifier.py <rownet b12 run> runs/kernels/wct-full/prob_b12 <plain rownet run>`; then `compare` against D20, plain and weighted (D5). Result 2026-12-06 on `rownet_p050_dx6_r8_s100__wct-rows-v1-tracks_b12__b12` (14,872 curves): out of fold, threshold chosen outside val60 at P >= 0.30: b12 0.7555, tune 0.7528, val60 0.7716 (unfiltered 0.7055). Against D20: +0.0517, 95% CI [+0.0339, +0.0684], better on 278, worse on 133; weighted to the test scan kinds +0.0371 [+0.0161, +0.0566]. ADOPTED (D5)

## 2. Submission

- [x] 2.1 If adopted: `decode-rows --set test` with the tuned settings, `select-submit --run <rownet test run> --model runs/models/<rownet b12 run>.pkl --source probs:runs/kernels/wct-full/prob_test` (owner's go before upload). Verify: zip checked. Done 2026-12-06: without flip 59445640, public 0.6892; with flip TTA (`row-models` 2.2) 59448951, public 0.6999 (D20 0.6646)

## 3. Docs

- [x] 3.1 DESIGN entry, IDEAS N4 status, tracing spec. Closed 2026-12-20: DESIGN D23, IDEAS N4 (ADOPTED as RowNet) and R2; the tracing spec is updated by this archive
