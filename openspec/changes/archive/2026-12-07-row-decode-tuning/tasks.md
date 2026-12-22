## 1. Screen

- [x] 1.1 Stage 1: `scripts/analysis/decode_grid.sh decode` over presence 0.35 / 0.40 / 0.50 / 0.60 / 0.70 x min_rows 4 / 8 / 16. Verify: unfiltered b12 score and curves per well for each point. Extended (score still rising at the edge): presence 0.70 / 0.80 / 0.90 x min_rows 16 / 32 / 64
- [x] 1.2 Stage 2: `scripts/analysis/decode_grid.sh union <p> <r>` on up to four points picked from 1.1. Verify: `python -m wct compare` of the best (chosen outside val60) against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5)

## 2. Submission and docs

- [x] 2.1 Not adopted (D25), so no submission. If adopted: decode test with the chosen values, union, `select-submit` (owner's go before upload). Verify: zip checked
- [x] 2.2 DESIGN entry either way; IDEAS status
