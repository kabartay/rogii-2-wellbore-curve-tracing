## 1. Filter

- [x] 1.1 Where network maps lose against the oracle. Verify: `miss_causes.py` on 100 b12 wells, masks vs `wct-full` maps (spurious 0.41 vs 1.71 per window; matched 3.47 vs 3.30; merged 1.66 vs 1.65)
- [x] 1.2 What spurious curves look like. Verify: `spurious.py colour_agglo_100_m1000__wct-full-prob_b12__b12 runs/kernels/wct-full/prob_b12 100` (length median 900 vs 11,000 px; mean probability median 218 vs 243)
- [x] 1.3 `FilteredTracer` with tests. Verify: `pytest tests/tracing` (passed; commit f7c0d2d)
- [x] 1.4 Threshold screen tuned on b12 without val60. Verify: `filter_screen.py` (lengths 0-15,000 x probabilities 0-210; best length >= 3,000, probability >= 200: tune 0.6495 vs 0.6044, val60 held out 0.6596 vs 0.6138)
- [x] 1.5 Registry key traced on b12 and compared with `colour_agglo_100_m1000` on the same maps. Verify: `compare` interval above zero (0.6509 vs 0.6058, +0.0452, CI [+0.0379, +0.0529], 327 better, 42 worse; reproduces the screen exactly) ADOPTED
- [x] 1.6 Submission with the adopted key. Verify: public score in DESIGN.md (owner's go; ref 59294357, public 0.6263 vs 0.5800, rank 140 of 259)

## 2. Docs

- [x] 2.1 DESIGN.md decision and results; tracing spec
