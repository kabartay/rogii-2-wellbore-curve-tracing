## 1. Screen

- [x] 1.1 `cut_shared_stretches` with unit tests (`tests/tracing/test_shared_cut.py`). Verify: pytest passes.
- [x] 1.2 `scripts/analysis/twin_cut.py` on `union_ft_dx16__b12`. Verify: "no cut" prints b12 0.8134; `python -m wct compare` of the chosen setting against `union_ft_dx16__b12__wan_t040`; D5 CI. Done: no cut 0.8134; best cut 0.7580, not adopted.

## 2. Adoption (only if 1.2 passes D5)

- [x] 2.1 Not needed: 1.2 failed D5 (D42). The cut in `select-submit` after the window addition; test zip rebuilt; the submission waits for the owner's go.

## 3. Docs

- [x] 3.1 DESIGN entry and IDEAS K7, adopted or not.
