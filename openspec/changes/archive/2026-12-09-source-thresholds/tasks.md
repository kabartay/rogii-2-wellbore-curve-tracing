## 1. Screen

- [x] 1.1 `scripts/analysis/source_thresholds.py`. Verify: ruff, mypy; equal thresholds reproduce the pipeline (0.20 / 0.20 on `union_ft__b12`: b12 0.7863)
- [x] 1.2 Run on `union_ft__b12` and `union_flip_d20base__b12` (o 0.5). Verify: `compare` of each chosen pair against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5). Done: 0.20 / 0.20 reproduces 0.7863. union_ft chosen RowNet 0.30 mask 0.20 (interior after extending to RowNet 0.25-0.50, mask 0.05-0.25): b12 0.7897, vs D24 +0.0050, CI [-0.0004, +0.0102]; vs its own pipeline +0.0034, CI [+0.0007, +0.0064]. D24 union chosen 0.30 / 0.25: +0.0008, CI [-0.0011, +0.0026]. Neither passes D5 against D24
- [x] 1.3 Stack with D29: R9 tracks decoded at `--max-dx 16`, union, classifier, per-source screen (RowNet 0.20-0.40, mask 0.15-0.35). Verify: `compare` against D24 (D5). Done: RowNet 0.25 / mask 0.30, b12 0.7960, +0.0113, CI [+0.0049, +0.0179]; weighted +0.0106, CI [+0.0002, +0.0204]; ADOPTED (D33)

## 2. Adoption (only if 1.2 passes D5)

- [x] 2.1 Per-source thresholds in `select-submit` (`--keep-mask`; `SelectJob.mask_threshold`; `suppress_twins` takes a threshold per curve, which the screen script also calls). Verify: pytest (scalar and equal per-curve thresholds give the same selection; by-source keeps)
- [x] 2.2 Test candidates (flip tracks and union for the chosen network), `select-submit`, owner's go before upload. Verify: zip checked. Done: test flip tracks (4,256 s MPS), dx16 decode, union `union_ft_dx16__test`, zip 1,000 rows (2 empty), 9,717 of 113,405 curves, 295.8 MB, checked; owner's go; public 0.7487 (submission 59592841)

## 3. Docs

- [x] 3.1 DESIGN entry either way; IDEAS K2a status. Done: D33, K2a
