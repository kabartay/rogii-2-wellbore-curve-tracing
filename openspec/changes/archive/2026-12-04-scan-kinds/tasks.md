## 1. Scan kinds

- [x] 1.1 Find the shift. Verify: `annotation_overlap.py 80` (b12 0.264, b01-b11 0.225-0.323); `test_shift.py` (AUC 0.598); layer gain per scan kind on b12 (RGB +0.0384, palette -0.0342)
- [x] 1.2 `ScanKind`, `Tracer.trace(..., kind)`, `ImageSource.kind`, `LayerConfig.skip_palette` with tests. Verify: `pytest -q` (85 passed)
- [x] 1.3 b12 run of `colour_agglo_100_m1000_f3000_p200_cl_hw9_nb_np`. Verify: `compare` against D17: 0.6897 vs 0.6870, +0.0027, CI [+0.0003, +0.0060]; weighted +0.0083, CI [+0.0008, +0.0179]; 16 wells changed, all palette
- [x] 1.4 Test-weighted comparison (D19). Verify: `python -m wct compare` D16 vs D11 weighted +0.0160 (plain +0.0289; public +0.0057)
- [x] 1.5 Submission (owner's go). Verify: ref 59325142, public 0.6493 vs 0.6344 (weighted b12 predicted +0.0083, plain +0.0027)

## 2. Docs

- [x] 2.1 DESIGN D18, D19; FINDINGS F7; DATA scan kinds; validation and tracing specs
