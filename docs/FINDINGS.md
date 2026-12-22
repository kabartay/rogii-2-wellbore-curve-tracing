# Findings

Results worth a write-up, each with its evidence (DESIGN entry, command, numbers). Only measured findings go here;
hypotheses stay in `openspec/changes/` and [IDEAS.md](IDEAS.md).

## F1. The metric drops short pieces, so curves must be written long (2026-12-03)

Curve-PQ resamples every curve at 1 px and drops, inside each 1,600-row window, every piece shorter than 50 px
before matching. The host baseline's tracer writes each skeleton chain as its own piece (5,798 pieces in one curve
of one b12 well), so on perfect pixels 13-38% of an annotated curve's points vanish before matching. Joining each
curve's chains through its junctions into long pieces (`component_paths`) lifts the b12 mask oracle from 0.6101 to
0.6796 (+0.0696, CI [+0.0591, +0.0801], 370 of 415 wells better). Evidence: DESIGN D8.

## F2. Ink colour separates half of the merged curves (2026-12-03)

With long pieces the oracle's loss is merging: about 2.4 predicted curves per window against 5.5 annotated ones.
47% of merged pairs differ in ink colour (darkest pixel within 2 px) by more than 100 RGB. Per-chain colours are
too noisy for a pairwise gate; agglomerative colour groups with a minimum group size of 1,000 px lift the b12 oracle
to 0.7704 (+0.0908, CI [+0.0766, +0.1057]). Evidence: DESIGN D10.

## F3. The network finds the annotated curves; its loss is the curves nobody annotated (2026-12-03)

Traced with the same tracer, the network's b12 maps (`wct-full` v1) and the annotation masks match almost the same
number of curves per window (3.30 vs 3.47) and merge the same (1.65 vs 1.66); the difference is spurious curves,
1.71 vs 0.41 per window. They are short (median 900 px against 11,000 px for paired curves) and faint (median mean
probability 218 against 243). Dropping curves under 3,000 px or under mean probability 200, tuned on b12 outside
val60, lifts b12 from 0.6058 to 0.6509 (+0.0452, CI [+0.0379, +0.0529]) and the public score from 0.5800 to 0.6263.
Evidence: DESIGN D11.

## F4. Batch 12 predicts the public leaderboard (2026-12-03)

Two submissions: b12 0.6058 -> public 0.5800, b12 0.6509 -> public 0.6263; the public score is about 0.025 below
b12 both times. The third breaks the pattern: colour layers (D16) gain +0.0289 on b12 but +0.0057 public (b12
0.6798 -> public 0.6320), so their gain transfers only in part to the test wells (other inks, scan colours or
more curves sharing strokes on b12). Evidence: DESIGN section 5.

## F5. Merges are curves sharing a stroke (2026-12-03)

With perfect pixels the remaining loss is merging (1.66 per window). In 1,595 merged pairs on 20 val60 wells the
two annotated curves touch (median smallest distance 0.1 px; 1% are over 20 px apart) and in 46% half or more of
the missed curve lies within 4 px of the other: the curves run on the same stroke for a stretch and then part.
Neither colour (D10 handles different colours), line style (D12) nor a simple bridge rule (D14) separates them; a
curve must be followed through the shared stroke. Evidence: DESIGN D12, D14; `scripts/analysis/merge_geometry.py`.

## F6. Shared strokes are separated by ink, not by pixels (2026-12-03)

Where several curves share a stroke, the mask is one blob whose skeleton is a chain of bubbles (a rendered val60
example has five curves of four colours inside a 10 px band), so skeleton rules cannot separate them (D14, D15).
The scan still shows each ink: adding, for every traced curve, an extra curve for every other colour present along
it lifts the val60 oracle from 0.7868 to 0.8103 and b12 on network maps from 0.6509 to 0.6798 (+0.0289, CI
[+0.0215, +0.0364]). A 9 px band without black layers, screened on the val60 oracle,
lifts b12 further to 0.6870 (+0.0072, CI [+0.0038, +0.0104]). The same idea as overlapping instance masks in
LineFormer (LITERATURE.md). Evidence: DESIGN D16, D17.

## F7. Test scans are stored differently from b12, and colour layers depend on it (2026-12-03)

Colour layers gained +0.0289 on b12 and +0.0057 public, about five standard deviations of a 300-well paired delta
(0.0045) below expectation. Annotation overlap is the same on b12 and b01-b11 (share of annotated length within
4 px of another curve 0.264 against 0.225-0.323), and our curve counts barely separate b12 from test (adversarial
AUC 0.60). Scan storage does: test has 57% RGB, 18% palette and 19% bilevel TIFFs, b12 79%, 6% and 7.5%. On b12
palette scans the layers lose 0.034 (RGB gains 0.038). Weighting b12 to the test mix of scan kinds brings b12 within
0.006-0.024 of the three public scores (plain: 0.025-0.048) and predicted the fourth submission's gain (weighted
+0.0037, public +0.0024; plain +0.0072). Evidence: DESIGN D18, D19.

## F8. Palette and bilevel scans cost the final score most, and the network is weaker on them (2026-12-17)

Curve-PQ on b12 by scan kind, and weighted to the test mix (wells: RGB 329, RGBA 30, palette 25, bilevel 31):

| Run | RGB | RGBA | Palette | Bilevel | b12 | Test mix | Public |
|---|---|---|---|---|---|---|---|
| D38 | 0.8270 | 0.8686 | 0.6994 | 0.7085 | 0.8134 | 0.7827 | 0.7780 |
| D48 | 0.8270 | 0.8804 | 0.7082 | 0.6979 | 0.8140 | 0.7829 | 0.7782 |
| D52 | 0.8553 | 0.9055 | 0.7861 | 0.8067 | 0.8511 | 0.8357 | 0.8505 |
| D53 | 0.8638 | 0.9065 | 0.8047 | 0.8276 | 0.8606 | 0.8481 | 0.8547 |
| D54 | 0.8617 | 0.9003 | 0.8068 | 0.8335 | 0.8591 | 0.8481 | 0.8523 |

The test mix explains most of the distance between b12 and the public score. Palette and bilevel scans are 38% of test
and score about 0.12 below RGB. Part of it comes from the network: the loss of `wct-rows-v1-ft2` on b12 crops (3 per
well, seed 7) is 1.917 on palette (25 wells, standard error 0.18) and 1.851 on bilevel (31 wells, 0.08), against 1.527
on RGB (85 wells, 0.09), although those crops hold fewer curves (3.9 and 2.8 against 4.6). Training drew every well
equally often; `rows_v3` visits palette and bilevel wells twice per pass. A public write-up of another entry
(github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition, Apache-2.0, read as text) reports the same
weakness for its second network on non-RGB scans.

Update 2026-12-20: D52's network (pretrained encoder, 16 times more crops, 15% of colour crops redrawn as palette and
15% as bilevel) halved the gap. On D53, palette scans are 0.059 and bilevel scans 0.036 below RGB, against 0.119 and
0.129 on D48. D52 changed several things at once, so the gain is not attributed to the redraws alone. For D52 to D54
the public score lies above the test-mix figure (by 0.0148, 0.0066 and 0.0042), where earlier it lay below it.

## F9. Only a stronger network moved the score late; selection absorbs small network gains (2026-12-20)

Gain of a new RowNet over the one before, decoded alone (raw) and through the full selection pipeline, on b12:

| Decision | Network | Held-out loss | Raw decode | Through the pipeline |
|---|---|---|---|---|
| D30 | fine-tune of v1 | - | +0.0219 | +0.0016, CI [-0.0042, +0.0074] |
| D48 | second fine-tune | - | +0.0044 | +0.0006, CI [-0.0060, +0.0062] |
| D52 | pretrained ResNet-34d, fresh crops, redrawn scans | 1.494 (D48's 1.630) | +0.0575 | +0.0371, CI [+0.0296, +0.0451] |
| D53 | D52 trained further | 1.521 | +0.0201 | +0.0095, CI [+0.0036, +0.0147] |
| D54 | D53 trained further at half the rates | 1.484 | +0.0038, CI [-0.0005, +0.0082] | -0.0015, CI [-0.0050, +0.0022] |

The selection steps (curve classifier, per-source thresholds, window cut, window addition) keep about half of a large
raw gain and none of a small one. Held-out loss did not rank the networks: D53 had a higher loss than D52 and scored
better, D54 a lower loss than D53 and did not. Only a full pipeline run on b12 decides. Combining existing networks
(D27, D47, soup in D49) never beat the best single one. Evidence: DESIGN D30, D48, D49, D52-D54.

## F10. Batch 12 predicted the private score; a b12 tie stayed a tie (2026-12-21)

| Run | b12 | Test mix | Public | Private |
|---|---|---|---|---|
| D52 | 0.8511 | 0.8357 | 0.8505 | 0.8484 |
| D53 | 0.8606 | 0.8481 | 0.8547 | 0.8599 |
| D54 | 0.8591 | 0.8481 | 0.8523 | 0.8642 |

b12 lies within 0.006 of the private score for all three, closer than the test-mix figure (0.010 to 0.016 below).
D53 and D54 tied on b12 (-0.0015, CI [-0.0050, +0.0022]) and swapped order between public (+0.0024 for D53) and
private (+0.0043 for D54). Picking both members of a tie, rather than a weaker hedge (D36), kept the better one either
way. Private is above public on every scored submission except D52. Evidence: DESIGN section 5.

