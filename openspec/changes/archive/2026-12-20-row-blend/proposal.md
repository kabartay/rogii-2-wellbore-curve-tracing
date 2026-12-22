## Why

`wct-rows-v1-ft2` was fine-tuned from `wct-rows-v1-ft` and ties it through the D38 pipeline (D48). Two networks of
one lineage can be averaged as weights at no cost per scan. D27 merged stored tracks of two unrelated networks and
lost; averaging their per-row distributions, which keeps the uncertainty of x, was never tested (IDEAS R10).

## What Changes

- `wct/models/row_decode.py`: `merge_probs` averages any number of passes slot by matched slot; `merge_flipped` uses it.
- `wct/models/row_blend.py`: `average_weights`, `RowBlend` (mean distribution) and `blend_nets`.
- `predict-rows --blend-with WEIGHTS --blend distributions|weights`.
- Screen on all 415 b12 wells (a 100-well screen would carry about +-0.013 of noise), then the D38 pipeline rebuilt
  on the best variant.

## Non-goals

New training; GPU quota; a further source in the union (D47).

## Falsified by

No variant's raw decode beats both v1-ft's and ft2's on the same wells; or the D38 pipeline rebuilt on the best one
does not beat D38 on b12 (D5).

## Cost

Screen about 3 h of MPS; pipeline about 2.5 h of CPU; test tracks 1.5-3 h only if b12 wins.
