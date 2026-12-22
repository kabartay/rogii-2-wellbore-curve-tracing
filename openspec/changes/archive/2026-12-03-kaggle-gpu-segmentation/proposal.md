## Why

The tracer needs probability maps from a network, and the scans (112 GB) and a GPU are on Kaggle, not on the
Mac. The host baseline trains a 1.56 M-parameter U-Net on batch 1 only and reports that more batches "help
clearly" (AGENTS.md). We need our own network trained on b01-b11, its maps of b12 on the Mac (so tracers can be
compared on real network output, not only on the mask oracle), and test predictions for a first submission.

## What Changes

- `wct/models`: the network (first the host's U-Net architecture, written from its description; then a stronger
  encoder if the rules' external-model clause and the kernel's internet setting allow pretrained weights),
  training crops and loss, tiled inference with overlap. torch only here; the layer rule keeps it out of
  `domain` and `tracing`.
- A kernel builder (`python -m wct build-kernel`) that embeds `wct/domain`, `wct/tracing` and `wct/models`
  with a source sha256, attaches `asimandia/rogii-wellbore-train` and `asimandia/rogii-wellbore-test`, trains,
  writes b12 probability maps (uint8 PNG per well), traces the test wells with a chosen tracer and writes
  `submission.csv.zip`.
- `NpzProbabilities`/`PngProbabilities` adapter so that `evaluate --source <kernel run>` traces downloaded maps
  locally.
- A submission writer and check (every sample id once, limits, zip).

## Non-goals

New tracers (separate change, measured on the mask oracle first); self-training on test scans; ensembling.

## Falsified by

A b12 score of our network + `baseline` tracer that is not above the host's 0.44 on `val60` (same tracer, more
training data should not lose).

## Cost

Host figure: about 6 h on Kaggle "GPU T4 x2" for the baseline run including test prediction. Our first run:
ESTIMATED 4-7 GPU hours of the weekly 30 (26 h 54 m left on 2026-12-02). Output: b12 maps ESTIMATED 1-3 GB.
Each push and each submission needs the owner's approval.
