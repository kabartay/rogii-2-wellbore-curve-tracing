## Why

RowNet v1 trained 14 epochs on 7,500 crops from 2,500 wells, the most the Kaggle kernel's RAM allows in one process
(about 0.9 GB per epoch growth). Its loss was still falling at the end (epochs 11-14: 1.587, 1.498, 1.452, 1.477).
A second process that starts from v1's weights and draws fresh crops gives a longer schedule and more crop variety
without the RAM limit (IDEAS R9). More wells at the same schedule did not help (D26).

## What Changes

- `RowKernelConfig.init_from`: slug of an earlier RowNet kernel whose `rownet.pt` is the starting point of training
  (attached as a kernel source; a saved training state still takes precedence). Excludes `weights_from`.
- Preset `rows_v1_ft`: init from `wct-rows-v1`, seed 1 (another 2,500 wells of b01-b11 and other crops, another batch
  order), 10 epochs, one-cycle at peak lr 3e-4 (v1: 1e-3), training only; tracks on the Mac (`predict-rows --flip`).
- The D24 pipeline on the new tracks, compared with D24.

## Non-goals

A new network size; training on b12; Kaggle-side tracks.

## Falsified by

The fine-tuned network through the D24 pipeline does not beat D24 (b12 0.7847) by the D5 rule.

## Cost

One Kaggle GPU kernel, about 2.4 GPU h (DERIVED from wct-rows-v1: crops 2,048 s, 667 s per epoch on 2 x T4); owner's
go before the push. Local: flip tracks on MPS (b12 about 37 min, test about 77 min), the D24 pipeline about 1.5 h.
