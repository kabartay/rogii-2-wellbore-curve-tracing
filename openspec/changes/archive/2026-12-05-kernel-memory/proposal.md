## Why

Two `wells4000` kernels were killed for memory: v1 after epoch 14, v2 after epoch 15 of 20. Resident memory grew by
about 0.9 GB per epoch (20.7 GB after epoch 2, 31.4 GB after epoch 14) although batches reuse fixed buffers. The
surviving checkpoint stopped mid one-cycle schedule, its learning rate never annealed, and it lost to `wct-full` on
b12 (D21). About 8.4 of this week's GPU hours went into these two runs; the 4,000-well question (IDEAS N1) is still
open.

## What Changes

- The kernel returns freed heap pages to the system after every epoch (`gc.collect` and glibc `malloc_trim(0)`) and
  logs resident memory before and after.
- Preset `wells4000e12`: the `wells4000` data with a 12-epoch schedule that completes below the memory seen at epoch
  14 even if the trim does not help. Kernel slug `wct-w4000e12`.
- Preset `full_s1`: `full` with seed 1 (other wells, crops, batch order and initialisation), a second fully
  trained network to average with `wct-full`. Kernel slug `wct-full-s1`.

## Non-goals

Finding the allocator's growth source; changing the network, crops or loss.

## Falsified by

Resident memory after trim still growing about 0.9 GB per epoch (the trim is then useless and is removed), or the
kernel failing before maps are written.

## Cost

About 4.5 GPU h for `full_s1` and about 4.7 GPU h (DERIVED: 4,000 s crops, 12 x 688 s epochs, 4,657 s of maps from wct-full v1); one b12 tracing run
and classifier screen locally.
