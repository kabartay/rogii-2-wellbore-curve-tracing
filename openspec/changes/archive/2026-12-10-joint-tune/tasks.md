## 1. Re-tune

- [x] 1.1 `D34Cut` and `added_parts` in `window_add.py`; `joint_tune.py`. Verify: ruff and mypy pass; (0.50, none) b12 0.8044 and (0.50, 0.40) b12 0.8134 in `logs/joint_tune_2026-12-10.log`.
- [x] 1.2 Run on `union_ft_dx16__b12` (tr 0.25, tm 0.30, o 0.5). Verify: `python -m wct compare` of the stored pair against D38's run; D5 CI. Done: +0.0008, CI [-0.0005, +0.0022], not adopted.

## 2. Docs

- [x] 2.1 DESIGN entry (D40) and IDEAS K5, adopted or not.
