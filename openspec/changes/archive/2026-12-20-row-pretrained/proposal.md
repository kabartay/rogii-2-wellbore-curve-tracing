## Why

Public 0.7782 is rank 244 of 584; the top is 0.915 and rank 50 is 0.886 (2026-12-17). Perfect selection on our
candidate pool reaches 0.886 on b12 (D37), so the network has to improve. Measured 2026-12-17:

- b12 scans hold about 110 crops per well, so b01-b11 hold about 600,000 (DERIVED). v1, v1-ft and v1-ft2 drew 22,500.
- Loss on 417 b12 crops: v1 1.688, v1-ft 1.667, v1-ft2 1.630, against a training loss of 1.358 and a floor of about
  0.5 (two-bin targets). The network both underfits and lacks data.
- 82% of annotated rows lie within 2 bins of their slot; 13% of curves are mostly on another stroke or missed, and
  carry 29% of the loss: recognition, not precision.
- Forward and backward on MPS per crop: RowNet v1 113 ms; a ResNet-34d encoder 91 ms.

Owner, 2026-12-17: Kaggle GPU only, no spend.

## What Changes

- `wct/models/rownet_encoder.py`: `EncoderRowNet`, RowNet's slots on a timm encoder (ResNet-34d, ImageNet weights,
  Apache-2.0) with a U-Net decoder and four transformer layers; each step supervises the last and one earlier
  layer drawn at random (supervising all of six made a step 1.7 times slower on MPS).
- `wct/models/row_stream.py`, `wct/kernel/row_rounds.py`: training on rounds of crops cut while the GPU works, from
  every b01-b11 well and never repeated; learning rate by steps or elapsed time; averaged weights; loss on held-out
  b12 crops during the run.
- Wells with palette or bilevel scans are visited twice per pass: 38% of test, 13% of b12, and the networks so far do
  worse on them (FINDINGS F8).
- `RowKernelConfig.stream`; the kernel gets internet only to download the encoder.
- Presets `rows_v3_smoke` (speed, memory) and `rows_v3`. Each push needs the owner's go.

## Non-goals

Paid compute; higher input resolution; self-training on test scans.

## Falsified by

Held-out loss after the long run not below v1-ft2's 1.630, or the D38 pipeline rebuilt on it not above D38 on b12 (D5).

## Cost

Smoke about 0.5 GPU h; long run up to 11.5 GPU h (14.46 h left to 2026-12-19 00:00 UTC, then 30 h); b12 tracks and
pipeline about 3.5 h on the Mac; test zip about 4 h.
