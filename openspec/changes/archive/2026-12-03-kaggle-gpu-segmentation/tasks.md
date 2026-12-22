## 1. Network and kernel

- [x] 1.1 `wct/models` (U-Net, crops, loss, tiled inference) with CPU unit tests on tiny inputs. Verify: `pytest tests/models` (5 passed); `pytest tests/kernel` runs the whole kernel on synthetic data on CPU (passed)
- [x] 1.2 Kernel builder embedding domain, models, kernel with a sha256; refuses a dirty tree. Verify: `python -m wct build-kernel --preset smoke` (git a99e336, sources b762855e...; the built script unpacks, imports and stops at the missing /kaggle/input when run locally)
- [x] 1.3 Smoke run on Kaggle (owner's go 2026-12-03, muhakabartay/wct-smoke v1, git a99e336): 20 training wells, 2 epochs, 5 b12 wells, 5 test wells. Verify: `scripts/kaggle/fetch_output.sh wct-smoke` (COMPLETE in 3 min; 2 GPUs; 640 crops in 59 s; 5 + 5 maps; traced locally with `--source probs:runs/kernels/wct-smoke/prob_b12`)

## 2. First full run

- [x] 2.1 Train on b01-b11 (owner's go). Verify: kernel completes; GPU hours recorded (muhakabartay/wct-full v1, git 10a7be4, sources 32e059a9...: COMPLETE 2026-12-03 05:22 UTC after 4.47 h of session time on 2x T4 = 4.47 h of GPU quota; crops 35 min, training 14 epochs 2.6 h, loss 1.33 -> 0.40, b12 maps 22 min, test maps 55 min; 415 + 1,000 maps, 7.1 GB)
- [x] 2.2 Maps of b12 downloaded; `evaluate --source probs:<folder> --tracer baseline` and `--tracer component_paths` on val60 and b12. Verify: baseline tracer vs host 0.44 on val60 (`colour_agglo_100_m1000` used instead of `component_paths`, the reference since D10: baseline val60 0.4655 vs host 0.44, b12 0.4471; colour tracer val60 0.6138, b12 0.6058, +0.1586 CI [+0.1442, +0.1738])
- [x] 2.3 Test submission file checked and, with the owner's go, submitted. Verify: public LB score in DESIGN.md (owner: "upload yourself"; `submit-file`, ref 59289820, public 0.5800, rank 155 of 259)

## 3. Docs

- [x] 3.1 DESIGN.md (decisions, results, submissions table), ARCHITECTURE.md (models layer), SUBMISSION.md (kernel workflow)
