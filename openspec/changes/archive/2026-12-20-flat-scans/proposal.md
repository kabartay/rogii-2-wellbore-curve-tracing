## Why

Palette and bilevel scans are 38% of test and 13% of b12, and the final pipeline scores about 0.12 lower on them
(FINDINGS F8). The storage itself is part of the cause: the same 249 crops of 83 b12 RGB wells, with
`wct-rows-v1-ft2` (2026-12-17):

| Crops drawn as | Loss | Against RGB (standard error) |
|---|---|---|
| RGB | 1.456 | |
| 909 px wide, colours kept | 1.476 | +0.020 (0.009) |
| Palette, colours of real b12 scans, error diffusion | 1.738 | +0.282 (0.043) |
| Bilevel, black below grey 200 | 2.508 | +1.052 (0.083) |
| Bilevel, black below grey 128 | 3.314 | +1.858 (0.170) |

Real palette and bilevel crops give 1.917 and 1.851. At level 200, 99% of the ink along 42 RGB wells' curves stays
(89% at 128), so at 200 the curves are still there; what goes is their colour and the contrast to the grid.

## What Changes

- `wct/kernel/flat_scans.py`: `to_bilevel`, `to_palette`, `FlatStyle` (shares of crops redrawn, on native pixels).
- `sample_row_crops(..., style)`; `RowStreamConfig.bilevel_share`, `palette_share`; `StoredScans` reads every training
  scan's kind and the colour tables of the palette ones from the file headers at run time.
- Preset `rows_v3_flat`: `wct-rows-v3` trained on, other crops, half its peak rates, 15% bilevel and 15% palette.

## Non-goals

Changing scans at inference; test scans in training; a push before `wct-rows-v3` has a b12 score.

## Falsified by

Held-out loss on palette and bilevel b12 crops not below `wct-rows-v3`'s, or the pipeline rebuilt on it not above the
best run on b12 (D5), plain or weighted to the test mix.

## Cost

About 4% more crop-cutting time (DERIVED: 0.46 s per well of 8 crops read and cut, +0.04 s bilevel, +0.07 s palette,
on the Mac). Training up to 11.5 GPU h of the quota that starts 2026-12-19 00:00 UTC; tracks and pipeline about
3.5 h and the test zip about 4 h on the Mac.
