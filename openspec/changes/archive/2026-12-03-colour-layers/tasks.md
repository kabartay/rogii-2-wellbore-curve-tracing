## 1. Layers

- [x] 1.1 Where merges happen. Verify: `merge_geometry.py colour_agglo_100_m1000__masks__val60 20` (1,595 pairs; median smallest distance 0.1 px; 1% over 20 px apart; 46% overlap half or more)
- [x] 1.2 Shared-stroke split (`split_shared_strokes`). Verify: val60 oracle `ss500` 0.7864, `ss2000` 0.7864 vs 0.7868 (no effect: the clean pattern is rare)
- [x] 1.3 `LayerTracer` with tests. Verify: `pytest tests/tracing/test_layers.py` (3 passed)
- [x] 1.4 Oracle screen. Verify: `colour_agglo_100_m1000_cl__masks__val60` 0.8103 vs 0.7868, +0.0235, CI [+0.0066, +0.0407], 15 better, 5 worse
- [x] 1.5 Network maps, defaults fixed before any screen. Verify: b12 `colour_agglo_100_m1000_f3000_p200_cl` 0.6798 vs 0.6509, +0.0289, CI [+0.0215, +0.0364], 128 better, 62 worse ADOPTED
- [x] 1.6 Setting screen on the val60 oracle (band width, share, black). Verify: `logs/layers_screen_val60.log` (hw9_nb 0.8185 vs 0.8103); b12 network maps `colour_agglo_100_m1000_f3000_p200_cl_hw9_nb` 0.6870 vs 0.6798, +0.0072, CI [+0.0038, +0.0104], 149 better, 41 worse ADOPTED (D17)
- [x] 1.7 Submission with the adopted key (owner's go). Verify: public score in DESIGN.md (ref 59305636, public 0.6320 vs 0.6263; rank 146 of 270)

## 2. Docs

- [x] 2.1 DESIGN D15, D16; FINDINGS F6; IDEAS; tracing spec
