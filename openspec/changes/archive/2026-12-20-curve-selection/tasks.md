## 1. Selection

- [x] 1.1 Loss budget. Verify: `loss_budget.py <D17 run> 0 3` (0.6870; no spurious 0.7529; per window pairs 3.46, missed 1.54, spurious 0.84)
- [x] 1.2 Features, scorer, use case, CLI with gates. Verify: `pytest -q`; `mypy wct scripts`
- [x] 1.3 Out-of-fold screen without scan-kind features. Verify: `curve_classifier.py` on `colour_agglo_100_m1000_cl_hw9_nb__wct-full-prob_b12__b12`: P >= 0.35 b12 0.7003, val60 0.7080; vs D17 +0.0133, CI [+0.0089, +0.0180], 220 better, 72 worse
- [x] 1.4 Screen with scan-kind features; test-weighted compare against D18. Verify: on the palette-skipping base `colour_agglo_100_m1000_cl_hw9_nb_np`, P >= 0.35: b12 0.7038 vs D18 +0.0141, CI [+0.0100, +0.0188]; weighted +0.0127, CI [+0.0083, +0.0172]
- [x] 1.5 Test submission with the model trained on all b12 (owner's go). Verify: ref 59344524, public 0.6646 vs 0.6493 (weighted b12 predicted +0.0127)

## 2. Docs

- [x] 2.1 DESIGN D20; FINDINGS; IDEAS T2; tracing spec. Closed 2026-12-20: DESIGN D20 and IDEAS T2 (ADOPTED as D20) hold the result; no FINDINGS entry (a method, not a finding); the tracing spec is updated by this archive
