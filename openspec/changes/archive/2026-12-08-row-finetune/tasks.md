## 1. Code

- [x] 1.1 `init_from` in `RowKernelConfig` and `run_rows`, preset `rows_v1_ft`. Verify: `pytest -q tests/kernel/test_kernel.py` (training from attached weights at lr 0 keeps them; `init_from` is a kernel source and excludes `weights_from`)

## 2. Kernel (owner's go before the push)

- [x] 2.1 `python -m wct build-kernel --preset rows_v1_ft --slug wct-rows-v1-ft`, push, fetch. Verify: `run.json` names `init_weights`, 10 losses, the first below v1's first epoch (2.925). Done 2026-12-08 (owner's go; git 0a9a267): 2.48 GPU h (crops 2,111 s, train 6,833 s, GPU peak 3.6 GB); losses 1.789, 1.628, 1.562, 1.541, 1.548, 1.482, 1.554, 1.424, 1.473, 1.446 (v1 ended at 1.477 on its own crops)
- [x] 2.2 Flip tracks on MPS: `predict-rows --weights runs/kernels/wct-rows-v1-ft/rownet.pt --set b12 --flip`. Verify: 415 tracks files; unfiltered `decode-rows` (p0.50 r8 dx6 s100) compared with v1's 0.7163. Done: 415 files in 1,975 s; unfiltered 0.7382 vs 0.7163, +0.0219, CI [+0.0157, +0.0284]

## 3. Pipeline and submission

- [x] 3.1 The D24 pipeline (union with the D20 mask run, classifier, twin suppression chosen outside val60). Verify: `compare` against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5). Done: t 0.20 o 0.5, b12 0.7863: +0.0016, CI [-0.0042, +0.0074]; weighted -0.0001, CI [-0.0089, +0.0082]; not adopted
- [x] 3.2 If adopted: test flip tracks, union with the D20 test run, `select-submit` (owner's go before upload). Verify: zip checked. Not adopted, so no test tracks and no submission
- [x] 3.3 DESIGN entry either way; IDEAS R9 status. Done: D30, R9
