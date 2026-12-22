## 1. Representation

- [x] 1.1 `wct.domain.rows` with tests; ceiling. Verify: `row_oracle.py val60 1,2,4,8,16` (1.0000, 0.9954, 0.9803, 0.9264, 0.7312)
- [x] 1.2 b12 ceiling. Verify: `row_oracle.py b12 2,3,4,6` (0.9945, 0.9866, 0.9761, 0.9508; crops hold at most 26 curves)

## 2. Model

- [x] 2.1 Crop geometry (`wct.domain.rows.RowCrop`, `RowTiling`) and targets (`wct/models/row_targets.py`) with tests. Verify: `pytest -q tests/models/test_rows_model.py` (round trip within 1 px)
- [x] 2.2 `RowNet`, matching loss (out-of-zone mass counts as absent), with tests. Verify: `pytest -q` (101 passed; loss falls to under 0.2 of its start on one crop)
- [x] 2.3 Decoding (`wct/models/row_decode.py`) and stitching (`wct/tracing/row_stitch.py`) with tests. Verify: `row_roundtrip.py val60` 0.9826
- [x] 2.4 MPS smoke: train on 120 b12 wells outside val60 (480 crops, 2,000 steps), decode 20 val60 wells. Verify: `scripts/models/rownet_smoke.py 120 2000 20`: loss 4.55 -> 1.96, val60 0.4307 (not a result)

## 3. Kernel

- [x] 3.1 Kernel entry `run_rows` (crops in RAM, training, slot tracks), `decode-rows`. Verify: `rows_smoke` rehearsed locally on CPU with b12 standing in for b01: tracks written and decoded
- [x] 3.2a Push v1 (owner's go, 2026-12-05, git d0c22d9). Verify: ERROR 2026-12-06 00:34 UTC at the first training step (`CUDA error: misaligned address` in the first conv; torch 2.11.0+cu130, the same build U-Net kernels ran on) after 2,117 s of crops (7,500 crops from 2,500 wells, resident 15.6 GB). Cause taken to be the 3-channel channels-last input view; fixed with `as_input` (contiguous NCHW) in training and inference. The RowNet kernel had only been rehearsed on CPU
- [x] 3.2b GPU smoke `rows_smoke` (owner's go, git cacb29f). Verify: COMPLETE with a finite loss and tracks for 5 b12 and 5 test wells. Done 2026-12-06 02:59 UTC: loss 7.6709 after 1 epoch, resident 3.1 GB, 5 + 5 track files, no CUDA error; v1 pushed again as version 2 the same minute
- [x] 3.2 Push `rows_v1` again (owner's go). Verify: COMPLETE; tracks for 415 b12 and 1,000 test wells. Done 2026-12-06 12:41 UTC (git cacb29f): 415 + 1,000 tracks files; loss 2.925 -> 1.477 over 14 epochs (best 1.452 at 13); resident memory 17.3 -> 22.6 GB
- [x] 3.3a Slot hops. Default decoding of v1's b12 tracks is rejected by the metric (one well: a piece longer than 2,000,000 px). On 40 random b12 wells, 3.95% of row steps inside a piece jump more than 50 px (169,351 of 4,287,316); the median gap between hops is 1 row, so a slot alternates between two curves, and only 21% of hops are single-row spikes; 1 of 40 wells breaks the length limit. Added `StitchConfig.smooth` (running median of x within runs) and `max_step` (cut a piece at a larger jump), both off by default. Verify: `pytest -q` (118 passed); `row_roundtrip.py val60` still 0.9826; `row_oracle.py val60 1,2` still 1.0000 / 0.9954
- [x] 3.3 Decode b12, tune stitching outside val60. Verify: `compare` against D20, plain and weighted (D5) (now including `--smooth` / `--max-step`). Result 2026-12-06 (presence 0.5, max_dx 6, min_rows 8; b12 / outside val60): smooth 5 or 9 rows always worse (0.6307 and 0.5463 at max_step 50), so the large jumps are mostly real curve detail, not slot hops; max_step 50 0.6849 / 0.6827, 100 0.7055 / 0.7031 (chosen), 200 0.7051 / 0.7027, 400 0.6809 / 0.6782, 800 rejected (a piece over 2,000,000 px). Against D20 (0.7038): +0.0017, 95% CI [-0.0170, +0.0194], better on 233, worse on 178; weighted -0.0153 [-0.0406, +0.0063]. Not adopted alone (D5); see `row-classifier` 1.2. Presence and min_rows not yet tuned

## 4. Docs

- [x] 4.1 DESIGN D23, IDEAS N4, FINDINGS (row ceiling). Closed 2026-12-20: DESIGN D23 and IDEAS N4 record the row ceiling (b12 0.9761); no separate FINDINGS entry
