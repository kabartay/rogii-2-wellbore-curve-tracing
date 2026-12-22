## 1. Code

- [x] 1.1 Conversion, `style` in the crop sampler, shares in the stream, preset. Verify: `.venv/bin/python -m pytest -q tests/kernel tests/models`.

## 2. Run

- [x] 2.1 After `wct-rows-v3` has a b12 score: push `rows_v3_flat` (owner's go). Verify: `kaggle kernels status muhakabartay/wct-rows-v3-flat`. NOT RUN, closed 2026-12-20: superseded. The Kaggle `wct-rows-v3` failed (D51), and `rows_v3_long` (D52, NVIDIA Brev L40) trained with this change's redraws from the start (15% palette, 15% bilevel), so `rows_v3_flat` was never pushed
- [x] 2.2 Held-out loss by scan kind and raw b12 against `wct-rows-v3`. Verify: `python -m wct compare <flat run> <v3 run>`. NOT RUN (see 2.1); no network without redraws was trained on the same schedule, so the redraws' own share of D52's gain is not measured
- [x] 2.3 If it wins: the pipeline. Verify: `python -m wct compare <final run> union_ft_dx16__b12__wan_t040`. Covered by D52: b12 0.8511 vs 0.8134, palette 0.7082 -> 0.7861, bilevel 0.6979 -> 0.8067 (with the encoder and data changes at once)

## 3. Docs

- [x] 3.1 DESIGN entry, IDEAS row, FINDINGS F8. Closed 2026-12-20: DESIGN D52 (cites `flat-scans`), IDEAS R12, FINDINGS F8 with the 2026-12-20 update
