## 1. Measurement

- [x] 1.1 NOT MET, closed 2026-12-20: the per-well difference below stayed unexplained. The mean matches (0.8863) and the terms sum to 1 - 0.8863 (1.2), so D39 stands as recorded. `scripts/analysis/oracle_budget.py`. Verify: its per-well oracle score equals `runs/union_ft_dx16__b12__wr_all_cut/scores.json` (max difference under 1e-6). OPEN 2026-12-10: mean 0.8863 as stored, but max per-well difference 3.56e-04; cause not found.
- [x] 1.2 Run on `union_ft_dx16__b12` with o 0.5 (the oracle does not depend on the keep thresholds). Verify: the terms sum to 1 - 0.8863.

## 2. Docs

- [x] 2.1 DESIGN entry (D39) and IDEAS: the share a better tracer can win back; the GPU decision goes to the owner.
