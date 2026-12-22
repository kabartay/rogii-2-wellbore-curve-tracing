## 1. Code

- [x] 1.1 `wct/tracing/snap.py`, `scripts/analysis/snap_screen.py`. Verify: `pytest -q` (points move to the centre of the nearest ink run, stay without ink, ignore other colours; the curve's colour is measured on it)

## 2. Screen

- [x] 2.1 Done 2026-12-08: D28, not adopted (unsnapped 0.7847; best w2 RowNet 0.7837, CI [-0.0013, -0.0007]). `snap_screen.py union_flip_d20base__b12 runs/kernels/wct-full/prob_b12 0.25 0.5 3`. Verify: unsnapped reproduces D24's 0.7847; `python -m wct compare` of the chosen variant against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5)

## 3. Submission and docs

- [x] 3.1 Not adopted, no submission. If adopted: snapping in `select-submit` (an option, off by default), test zip from D24's test run, owner's go before upload. Verify: zip checked
- [x] 3.2 DESIGN entry either way; IDEAS R5 status
