## 1. Code

- [x] 1.1 Network, batched loss, streaming trainer, crop rounds, config and builder. Verify: `.venv/bin/python -m pytest -q tests/models/test_row_stream.py tests/kernel`.

## 2. Kaggle

- [x] 2.1 Smoke `wct-rows-v3-smoke` (owner's go 2026-12-17): crops per second, memory, encoder download. Verify: `run.json`. Complete in 12 min (git ac8460b): 7.8 crops/s in the last round, no wait for crops, GPU peak 6.8 GB, held-out loss 2.370 after 120 steps and 2.247 after 180.
- [x] 2.2a Failure 2026-12-17 of the first `wct-rows-v3` (git b6bf20e): killed about 7 min after the start, in round 1, with no log line about memory. Cause (measured on the Mac, not on Kaggle): each crop worker holds 1.5-2.3 GB because a scan is decoded whole, and two rounds of 344 wells take 8.9 GB more in the parent; the smoke had 120 wells a round, so it did not test this. Fix: 120 wells a round, curve texts compressed in memory, freed memory returned after every well, free memory logged every round, and a clean stop with saved weights below 1.5 GB. Verify: `.venv/bin/python -m pytest -q tests/models/test_row_stream.py tests/kernel`.
- [x] 2.2 Preset `rows_v3` sized from the smoke; push `wct-rows-v3` (owner's go 2026-12-17, given with the smoke's). Verify: `run.json` held-out loss against 1.630. The Kaggle run was killed at round 97 of 300 (D51); the Brev run `wct-rows-v3-long` completed, held-out loss 1.494 (D52).

## 3. Screen on b12

- [x] 3.1 `predict-rows --flip` on b12, decode as D33. Verify: `python -m wct compare <decode run> rownet_p050_dx16_r8_s100__wct-rows-v1-ft2-mps-flip-tracks_b12__b12`. `wct-rows-v3-long`: 0.8051 vs 0.7476.
- [x] 3.2 If it wins: the D38 pipeline rebuilt on it, then the test zip. Verify: `python -m wct compare <final run> union_ft_dx16__b12__wan_t040`. b12 0.8511 vs 0.8134 (D52); test zip submitted 2026-12-17 (60029490), public 0.8505.

## 4. Docs

- [x] 4.1 DESIGN entry, IDEAS, HANDOFF. D51, D52; IDEAS R12; `docs/HANDOFF_2026-12-18.md`.
