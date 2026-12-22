## 1. Measure

- [x] 1.1 `scripts/analysis/oracle_select.py`. Verify: ruff, mypy
- [x] 1.2 Run on `union_flip_d20base__b12` (t 0.25 o 0.5) and `union_ft__b12` (t 0.20 o 0.5). Verify: `pipe` reproduces the stored `__nms_` scores (0.7847, 0.7863); `compare` of the two `__or_any` runs. Done: pipe 0.7847 / 0.7863 reproduced; D30 - D24 any +0.0079, CI [+0.0020, +0.0142]; major +0.0110, CI [+0.0008, +0.0214]

## 2. Docs

- [x] 2.1 DESIGN entry with the headroom per selection; next step named in IDEAS. Done: D31; IDEAS section 5 (K1, K2)
