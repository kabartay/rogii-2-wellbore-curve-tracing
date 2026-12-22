## 1. Kernel

- [x] 1.1 `_release_memory` after every epoch checkpoint; preset `wells4000e12`. Verify: `pytest -q`; `build-kernel --preset wells4000e12 --slug wct-w4000e12`
- [x] 1.2 Push (owner's go, 2026-12-04) and complete. Verify: COMPLETE; trim freed nothing (19.7 -> 29.9 GB over 12 epochs), so `_release_memory` was removed (falsified)
- [x] 1.3 Score b12 maps with the D20 base and classifier. Verify: 0.6992 vs 0.7038, -0.0047, CI [-0.0103, +0.0012]; weighted -0.0025: not adopted

- [x] 1.4 `full_s1` kernel (owner's go, 2026-12-04), maps averaged with wct-full. Verify: alone 0.6973 (-0.0065), averaged 0.7025 (-0.0013, CI [-0.0072, +0.0040]; weighted -0.0006): not adopted

## 2. Docs

- [x] 2.1 DESIGN D22; IDEAS N1 rejected
