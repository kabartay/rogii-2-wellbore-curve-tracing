## 1. Diagnosis

- [x] 1.1 Split at every junction by direction (`junction`). Verify: val60 oracle (0.4520 vs 0.6365; 113 curves per well: sharp spikes of log curves break into separate curves) REJECTED
- [x] 1.2 Split only at confident crossings (`junction_x`). Verify: val60 oracle (0.5896; missed unchanged at 2.38 per window) REJECTED
- [x] 1.3 Cause of misses. Verify: `scripts/analysis/miss_causes.py baseline__masks__val60 20` (per window 2.23 uncovered, 1.09 merged, 0.00 fragmented). Window by window on one val60 well: one predicted curve of 5,798 pieces; the metric drops every piece under 50 px in a window, so 13-38% of each annotated curve's points are lost before matching

## 2. Long pieces

- [x] 2.1 Join a curve's chains through its junctions (`component_paths`). Verify: val60 oracle 0.6910 vs 0.6365, +0.0545, CI [+0.0365, +0.0766], 55 of 60 better; uncovered 0.00 per window
- [x] 2.2 With crossing splits (`junction_xp`). Verify: val60 0.6618 (below `component_paths`) REJECTED
- [x] 2.3 Colour-gated joins (`colour_paths_40`, `colour_paths_80`). Verify: val60 0.5917 and 0.6345 vs `component_paths` 0.6910 (56-68 curves per well) REJECTED
- [x] 2.4 Adoption on b12. Verify: `compare component_paths__masks__b12 baseline__masks__b12` (0.6796 vs 0.6101, +0.0696, CI [+0.0591, +0.0801], 370 of 415 better) ADOPTED

## 3. Docs

- [x] 3.1 DESIGN.md (D7-D9, results), ARCHITECTURE.md (tracing modules)
