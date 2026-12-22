## 1. Code

- [x] 1.1 `merge_probs`, `row_blend`, `predict-rows --blend-with`. Verify: `.venv/bin/python -m pytest -q tests/models`; ft2's stored tracks reproduce exactly on 4 b12 wells.

## 2. Screen

- [x] 2.1 All of b12: weights (v1-ft + ft2), distributions (v1-ft + ft2), distributions (v1 + v1-ft + ft2), each with flip, decoded as D33. Verify: `python -m wct compare <decode run> rownet_p050_dx16_r8_s100__wct-rows-v1-ft2-mps-flip-tracks_b12__b12` and the same against v1-ft's. Weights, 2026-12-17: 0.7530 vs ft2 0.7476, +0.0054, CI [+0.0011, +0.0101]; vs v1-ft 0.7432, +0.0098, CI [+0.0061, +0.0135]. Distributions of two: 0.7517, +0.0041 vs ft2, CI [+0.0007, +0.0075]; of three: 0.7493, +0.0017, CI [-0.0023, +0.0056].
- [x] 2.2 If it wins: the D38 pipeline rebuilt on it. Verify: `python -m wct compare <final run> union_ft_dx16__b12__wan_t040`. 2026-12-17: `union_soup12_dx16__b12__wan_t030` 0.8149, +0.0014, CI [-0.0027, +0.0053]: not adopted (D49).

## 3. Docs

- [x] 3.1 DESIGN entry, IDEAS R10.
