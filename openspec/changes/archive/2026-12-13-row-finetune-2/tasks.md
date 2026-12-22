## 1. Kernel

- [x] 1.1 Preset `rows_v1_ft2`. Verify: `tests/kernel/test_kernel.py::test_second_fine_tune_starts_from_the_first`.
- [x] 1.2 Build and push `wct-rows-v1-ft2` (owner's go 2026-12-13). Verify: `kaggle kernels status muhakabartay/wct-rows-v1-ft2` COMPLETE, `run.json` loss. Pushed 04:14 UTC (git c01fdd0), complete by 08:04; crops 2,026 s, training 6,772 s; loss 1.492 -> 1.358 (v1-ft ended 1.446).

## 2. Screen on b12

- [x] 2.1 `predict-rows --flip` on b12, decode as D33, compare with v1-ft's decode. Verify: `python -m wct compare <decode run> rownet_p050_dx16_r8_s100__wct-rows-v1-ft-mps-flip-tracks_b12__b12`. 0.7476 vs 0.7432, +0.0044, CI [-0.0021, +0.0107] (tracks 1,772 s on MPS).
- [x] 2.2 If the decode wins: union and the D38 models. Verify: `python -m wct compare <final run> union_ft_dx16__b12__wan_t040`. `union_ft2_dx16__b12__wan_t030` 0.8140 vs 0.8134, +0.0006, CI [-0.0060, +0.0062]: NOT ADOPTED (D48).

## 3. Docs

- [x] 3.1 DESIGN entry (D48), IDEAS R11.
