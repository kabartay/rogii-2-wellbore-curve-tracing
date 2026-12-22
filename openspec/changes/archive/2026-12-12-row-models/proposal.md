## Why

RowNet v1 (`row-curves`) is one network at one size, trained once. Once it scores on b12 there are three cheap ways to
improve it and only about 2 GPU h left this week: test-time augmentation needs no training at all, and the network's
size and the number of training wells are the two levers that do not raise the crops held in RAM (kernel memory grows
0.9 GB per epoch, D22). These variants are prepared now so that each can be pushed the moment v1's result and timings
are known.

## What Changes

- `RowModelConfig` (`wct/models/rownet.py`): RowNet's size as configuration; defaults are v1's network.
- Flip test-time augmentation (`wct/models/row_decode.py`): `unflip`, `merge_flipped` (Hungarian matching of the
  flipped pass's slots to the plain pass's, then averaged distributions), `tracks_from_probs`; `predict_tracks(flip=)`.
- `RowKernelConfig`: `model`, `weights_from` (load `rownet.pt` from an earlier kernel of this account, attached as a
  kernel source, and skip crops and training), `tta_flip`, `kernel_sources()`; configs without these keys (v1's
  `run.json`) read back with the defaults. The kernel builder lists the kernel sources in the metadata.
- `python -m wct predict-rows`: the kernel's track writing on the Mac (MPS) from a downloaded `rownet.pt`, with or
  without flip; output is a kernel-style `tracks_<set>` folder that `decode-rows` reads.
- Presets, not pushed: `rows_v1_tta` (v1's weights, flip TTA, inference only), `rows_v2_wide` (wider trunk and
  transformer, v1's data), `rows_v2_wells` (3,750 wells x 2 crops, the same 7,500 crops in RAM).

## Non-goals

Pushing any of them (each push needs the owner's go and v1's measured timings); fine-tuning from v1's weights (a
later preset if a longer schedule is wanted); ensembles of several networks.

## Falsified by

Per preset, after decoding is tuned outside val60: its b12 score not above v1's by the D5 rule. `rows_v1_tta` is also
rejected if its inference time is more than twice v1's for no gain.

## Cost

Local: code and tests (done); flip TTA of v1 runs on the Mac's GPU (`predict-rows`, about 70 min for b12 and test, no
GPU quota). Kaggle: per preset one GPU kernel; `rows_v1_tta` (fallback only) about twice v1's inference time,
`rows_v2_*` about v1's whole run or more for the wide network (DERIVED from wct-rows-v1's `run.json` before a push).
