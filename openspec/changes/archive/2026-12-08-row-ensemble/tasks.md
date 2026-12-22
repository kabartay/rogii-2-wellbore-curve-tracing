## 1. Code

- [x] 1.1 `row_ensemble`, `merge-tracks`, public `save_tracks`. Verify: `pytest -q` (149 passed: self-merge unchanged, slots paired whatever their order, presence-weighted column, a lone slot at half presence, three networks equal, `--max-gap` keeps far pairs apart); v1 tracks merged with themselves are byte-identical to v1's on 20 b12 scans

## 2. Screen

- [x] 2.1 Done 2026-12-08: D27, not adopted (0.7745 vs 0.7847, CI [-0.0164, -0.0035]); `--max-gap` 2 / 4 unfiltered 0.6500 / 0.6715 vs v1 0.7163. Merge v1 and v2 flip tracks for b12; decode p0.50 r8 s100; union with the D20 mask run; classifier; twin suppression screen. Verify: `python -m wct compare` against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5)

## 3. Submission and docs

- [x] 3.1 Not adopted, no submission. If adopted: merge test tracks, decode, union with the D20 test run, `select-submit` (owner's go before upload). Verify: zip checked
- [x] 3.2 DESIGN entry either way; IDEAS R10 status
