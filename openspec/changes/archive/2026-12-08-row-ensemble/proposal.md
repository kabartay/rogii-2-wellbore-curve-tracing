## Why

Two RowNets now have flip tracks for b12 and test on the Mac: v1 (`wct-rows-v1`, in D24) and v2 (`wct-rows-v2-wells`,
D26: 1.5x the wells, alone 0.7767 vs D24 0.7847 on b12). Their per-well scores differ widely (170 better, 235
worse), so their errors are partly independent. Averaging matched slots, as flip test-time augmentation does
(D23: +0.0059 with the classifier), may beat either network alone (IDEAS R10). No GPU is needed.

## What Changes

- `wct/tracing/row_ensemble.py`: merge several networks' slot tracks of one crop. Slots are matched to the running
  merge with `merge_flipped`'s cost (presence difference plus capped column distance), absent slots pad either
  side, and matched slots get the mean presence and the presence-weighted mean column; merged slots are kept as the
  kernel keeps them (presence 0.3 on 4 rows).
- `python -m wct merge-tracks <tracks...> --out <folder>`: writes merged `<id>.npz` files that `decode-rows` reads
  unchanged, plus `merge.json` naming the sources.
- `--max-gap`: optionally keep a matched pair whose columns lie further apart than this as two slots.
- `wct.kernel.run_rows._save_tracks` becomes public `save_tracks` (same bytes).

## Non-goals

Merging the networks' full distributions (only stored tracks exist); weighting networks; training another network.

## Falsified by

The merged v1 + v2 tracks, through the D24 pipeline (decode p0.50 r8 s100, union with the D20 mask run, classifier,
twin suppression chosen outside val60), do not beat D24 (b12 0.7847) by the D5 rule.

## Cost

Local CPU only: merging takes about a minute per 100 scans; the D24 pipeline about 1.5 h at 3 workers.
