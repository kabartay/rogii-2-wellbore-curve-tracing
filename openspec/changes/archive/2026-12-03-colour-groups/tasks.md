## 1. Colour

- [x] 1.1 Colour of merged pairs. Verify: `scripts/analysis/merge_colours.py component_paths__masks__val60 20` (2,201 merged pairs; ink-colour distance median 0, 75th percentile 255; 47% above 100)
- [x] 1.2 Ink colour alone (`component_paths_ink`). Verify: val60 0.6912 vs 0.6910 (no effect)
- [x] 1.3 Pairwise ink-colour gate (`colour_ink_paths_80`). Verify: val60 0.7065, +0.0155, CI [-0.0202, +0.0535]; 44 curves per well
- [x] 1.4 Agglomerative groups (`colour_agglo_60`, `colour_agglo_100`). Verify: val60 0.7154 and 0.7214, CIs span zero; losers are wells split into 100+ short fragments (median ~700 px)
- [x] 1.5 Minimum group size (`colour_agglo_100_m1000`, `_m3000`). Verify: val60 0.7868 (+0.0958, CI [+0.0633, +0.1339], 31 better, 8 worse) and 0.7799
- [x] 1.6 Adoption on b12. Verify: `compare colour_agglo_100_m1000__masks__b12 component_paths__masks__b12` (0.7704 vs 0.6796, +0.0908, CI [+0.0766, +0.1057], 229 better, 65 worse) ADOPTED

## 2. Docs

- [x] 2.1 DESIGN.md D10 and results
