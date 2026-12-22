## 1. Diagnose

- [x] 1.1 `stitch_diagnose.py runs/kernels/wct-rows-v1-mps-flip/tracks_b12`. Verify: counts printed. Done 2026-12-08: of about 255,000 ends reaching a boundary, 246,004 joined (96.5%); unjoined per side about 3,100 with a counterpart within 6 px taken by another track, 1,100 at 6-10 px, 660 at 10-16 px, 500 at 16-25 px, 540 at 25-50 px, 2,900 beyond 50 px, 3 without shared rows

## 2. Screen

- [x] 2.1 Unfiltered `decode-rows --max-dx` 10 / 16 / 24 (p0.50 r8 s100). Verify: `compare` against dx 6. Done: dx 10 0.7197, dx 16 0.7211 vs dx 6 0.7163 (dx 10: +0.0034, CI [+0.0023, +0.0048], 120 better, 5 worse)
- [x] 2.2 The best through the D24 pipeline (union with the D20 mask run, classifier, twin suppression). Verify: `compare` against `union_flip_d20base__b12__nms_t025_o050` (plain and weighted; D5). Done: dx 16 +0.0034, CI [-0.0000, +0.0070]; dx 24 +0.0010, CI [-0.0032, +0.0052]; not adopted

## 3. Submission and docs

- [x] 3.1 If adopted: decode test with the chosen `--max-dx`, union with the D20 test run, `select-submit` (owner's go before upload). Verify: zip checked. Not adopted, so no submission
- [x] 3.2 DESIGN entry either way; IDEAS R3 status. Done: D29, R3
