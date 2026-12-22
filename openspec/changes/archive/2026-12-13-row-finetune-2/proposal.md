## Why

D46 and D47: a wider network and a second network in the pool both lose to D38. The one RowNet change with a
measured gain is R9's fine-tune (D30: raw decode +0.0219 over v1; stacked into D33). Owner, 2026-12-13: push a
second fine-tune of `wct-rows-v1-ft`.

## What Changes

- `wct/kernel/config.py`: preset `rows_v1_ft2`, `rows_v1_ft`'s schedule (10 epochs, one-cycle peak 3e-4, batch 16)
  started from `wct-rows-v1-ft` (`init_from`) on crops drawn with seed 2; training only.
- Kernel `wct-rows-v1-ft2` pushed on the owner's go; tracks on the Mac, then the D38 pipeline on b12.

## Non-goals

Other schedules or sizes; a third RowNet in the union (D47).

## Falsified by

The D38 pipeline rebuilt on the new network's tracks does not beat D38 on b12 (D5); a raw decode no better than
v1-ft's 0.7432 stops the chain early.

## Cost

About 2.5 Kaggle GPU h (wct-rows-v1-ft: 2.48 h); about 70 min of MPS for b12 tracks, 2.5 h of local CPU for the
pipeline; test tracks (about 80 min) only if b12 wins.
