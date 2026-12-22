# Ideas

Ranked by expected b12 gain per hour. Gains are ESTIMATED unless marked MEASURED. Unit values (DERIVED from the
per-window counts of the adopted tracer on 100 b12 wells, `miss_causes.py`, 2026-12-03: 3.19 matched, 2.35
missed, 0.68 spurious, mean pair F about 0.96, score about 0.65):

- removing 0.1 spurious curve per window: about +0.007;
- turning 0.1 merged (missed) curve per window into a matched one: about +0.012.

Where the loss is now (D11 tracer on network maps, per window): merged 1.63 (the oracle has 1.66: a tracer
problem), spurious 0.68 (oracle 0.41), low precision 0.41 (0.39), uncovered 0.28 (0.01; partly real curves the
filter drops), fragmented 0.03.

## 1. Tracer, local (no GPU)

| Id | Idea | Est. gain | Status |
|---|---|---|---|
| T2 | Better spurious filter: a per-curve classifier (length, mean and minimum probability, stroke width, colour, x position in the track, vertical coverage) cross-validated on b12 instead of two thresholds | ceiling +0.02 (spurious 0.68 -> 0.41) plus part of the 0.28 uncovered | ADOPTED as D20 (b12 out of fold 0.7038, +0.0141 vs D18) |
| T8 | Colour-layer settings (band width, presence share, black layers) and layers for same-colour curves by line style (dash pattern along the band) | +0.005 to +0.01 (val60 oracle: 9 px band 0.8157, no black 0.8120 vs 0.8103) | screening 2026-12-03 |
| T7 | Shared strokes followed through the skeleton | superseded by colour layers (D16) for different colours; same-colour bands remain | parked: real shared strokes are bubble chains (D15) |
| T4 | Same-colour merges by geometry: at a junction cluster, continue the chain whose x-velocity and curvature agree | as T3 | D7 rejected direction rules at every junction (zigzag spikes); only for clusters joining two long same-colour groups |
| T5 | Wrap-around at track edges (annotators continue a curve at the other edge) | small (6 of 5,913 wells have long jumps; more may wrap briefly) | not started |

## 2. Network, Kaggle GPU (every push needs the owner's go)

| Id | Idea | Est. gain | Status |
|---|---|---|---|
| N1 | More training wells, longer: 4,000 wells of b01-b11 at 16 crops each (the 64,000-crop arrays of v1 take about 17 GB of Kaggle's RAM, so wells x crops cannot grow), 20 epochs | uncovered 0.28 and spurious 0.68 per window are the network's share; +0.02 to +0.05 | REJECTED (D22): the completed 12-epoch run scores 0.6992 vs 0.7038 with the classifier; another seed 0.6973, averaged maps 0.7025 |
| N2 | Test-time augmentation at inference (horizontal flip, mean of the two maps) | +0.005 to +0.01 | cheap to add with N1; doubles inference (about 1.3 h -> 2.6 h) |
| N3 | Larger U-Net (channels 32-256) or more crop context (384 px) | unknown | after N1, one change at a time |
| N4 | Curve-identity output (an embedding or a direction field per pixel) for same-colour merges | large but long | ADOPTED as RowNet (D23; row form ceiling b12 0.9761): wct-rows-v1 + classifier + flip TTA, b12 0.7613, public 0.6999; follow-ups in section 4 |

## 4. RowNet follow-ups (after wct-rows-v1 scores)

Gains are unknown until v1 has a b12 score; the order is by cost. Every row is screened against the tuned v1 run by D5.

| Id | Idea | Cost | Status |
|---|---|---|---|
| R1 | Decoding settings: `--presence`, `--max-dx`, `--min-rows`, tuned outside val60 | local, minutes unfiltered, about 1.5 h per point through the D24 pipeline | NOT ADOPTED (D25): best unfiltered p0.80 r128 0.7405 vs 0.7163, but through the D24 pipeline 0.7830 vs 0.7847 |
| R2 | Curve classifier on RowNet curves: D20's scan and map features plus 8 decoder features (presence mean / p10 / min, rows, crops spanned, fill between first and last row, share of the scan, strength rank) | local, about 10 min features + rescoring | ADOPTED (D23): b12 0.7055 -> 0.7555, public 0.6892 |
| R3 | Diagnose stitching: chains that end at a crop boundary and restart in the next crop (joins refused by `max_dx` or `min_shared`); curves split at boundaries are fragments the metric leaves unpaired | local | done, not adopted (D29: dx 16 +0.0034, CI [-0.0000, +0.0070]) |
| R4 | RowNet and mask curves together: both sets as candidates for one classifier, with the source and the distance to the nearest curve of the other source as features; of two candidates on the same rows within a few px, keep the likelier. RowNet should find curves sharing a stroke, the mask pipeline gives precise x | local | ADOPTED (D24): b12 0.7847 with twin suppression, public 0.7341 |
| R5 | Snap x to ink: move each decoded row's x to the nearest pixel of the curve's ink colour within a bin or two (stride-2 output, sub-bin estimate); raises pair F, not pairs | local | NOT ADOPTED (D28): w2 0.7837 vs D24 0.7847, larger windows worse; annotations are not on the ink centre |
| R6 | Flip test-time augmentation from v1's weights, inference only | Mac GPU (MPS): about 70 min for b12 + test, no Kaggle quota | ADOPTED (D23): b12 +0.0105 unfiltered, +0.0059 with the classifier; public 0.6892 -> 0.6999 |
| R7 | Wider network (trunk 24-256, transformer 192) on v1's data | GPU: about v1's run or more | NOT ADOPTED (D46, 2026-12-12): b12 through the D38 pipeline 0.8033 vs D38 0.8134, -0.0101, CI [-0.0172, -0.0038]; raw decode -0.0175 vs v1-ft |
| R8 | 1.5x the wells at the same crops in RAM (3,750 x 2) | GPU: about v1's run | NOT ADOPTED (D26): b12 0.7767 vs D24 0.7847 through the D24 pipeline; 3.48 GPU h |
| R9 | Fine-tune from v1's weights on freshly drawn crops (a new process, so the 0.9 GB per epoch growth starts again): a longer schedule without the RAM limit | GPU: 2.48 h | NOT ADOPTED (D30): unfiltered +0.0219 over v1, through the D24 pipeline +0.0016, CI [-0.0042, +0.0074] |
| R10 | Several RowNets merged per crop by the same slot matching as R6 | GPU for each extra network | NOT ADOPTED (D27) for stored tracks: b12 0.7745 vs D24 0.7847. NOT ADOPTED (D49, 2026-12-17) for averaged weights or distributions: raw decode up to +0.0054 over ft2, but through the D38 pipeline b12 0.8149 vs 0.8134, +0.0014, CI [-0.0027, +0.0053] |
| R11 | Second fine-tune: `wct-rows-v1-ft`'s network, 10 more epochs on crops of another 2,500 wells (seed 2) | GPU: about 2.5 h | NOT ADOPTED (D48, 2026-12-13): raw decode +0.0044 (CI incl. 0); through the D38 pipeline b12 0.8140 vs 0.8134, +0.0006, CI [-0.0060, +0.0062] |
| R12 | Pretrained RowNet: ImageNet ResNet-34d encoder, U-Net decoder, 4 transformer layers, streamed fresh crops from b01-b11, 15% of colour crops redrawn as bilevel and 15% as palette | GPU: 3.6 h on an L40 (Brev credit) | ADOPTED (D52, 2026-12-17): held-out loss 1.494 vs 1.630; through the D38 pipeline b12 0.8511 vs D48 0.8140, +0.0371, CI [+0.0296, +0.0451]; public 0.8505. The Kaggle run of the same network was killed at round 97 of 300 (D51). Continuations: `rows_v3_more` ADOPTED (D53, b12 0.8606, public 0.8547); `rows_v3_final` NOT ADOPTED (D54, b12 0.8591, -0.0015, CI [-0.0050, +0.0022]) |

## 5. Selection (after D31)

D31: on D30's union (fine-tuned RowNet + D20 masks) the pipeline keeps 2,024 curves the metric never pairs; removing
them is worth +0.0259 on b12 (0.7863 -> 0.8122). Every row is screened against D24 by D5 on D30's union.

| Id | Idea | Cost | Status |
|---|---|---|---|
| K1 | Diagnose the wrong keeps: source (RowNet or mask), scan kind, length, chance, whether a kept twin covers them, which window loses | local, minutes | DONE (D32): 904 costly wrong keeps; masks 63.6% wrong vs RowNet 24.8%; chances calibrated; twins and scan kind not the cause; gain concentrated in few wells |
| K2a | Separate thresholds for RowNet and mask curves, chosen outside val60 (same chances, same twin suppression) | local, about 1 h | ADOPTED with R9 and 16 px joins (D33): b12 0.7960, +0.0113 vs D24, CI [+0.0049, +0.0179] |
| K2b | Window-aware selection: keep or cut each kept curve per 1,600-row window by a part classifier | local, a day | ADOPTED (D34): b12 0.8044, +0.0084 vs D33, CI [+0.0045, +0.0125]; public 0.7585; oracle ceiling of the cut 0.8409 |
| K2c | Part classifier with context (`window-context`): stacked chances of the same curve's neighbouring windows and its min / mean / max part chance; mask probability and RowNet presence along the part; union candidates in the window and near the part | local, a day | NOT ADOPTED (D35): part AUC 0.8905 -> 0.9002, b12 best +0.0010, CI [-0.0016, +0.0034] |
| K3 | Per-window recall: add dropped candidates' parts in windows where they are likely paired (a part classifier over dropped candidates, after D34's cut) | local, a day | ADOPTED (D38): b12 0.8134, +0.0090 vs D34, CI [+0.0061, +0.0121], with new-recall labels (twins labelled unpaired); oracle D37 0.8863; public 0.7780 (D34 0.7585) |
| K4 | Loss budget of the recall oracle: shape, untraced, fragmented, other | local, an hour | MEASURED (D39): loss 0.1137 = shape 0.0713, other 0.0210, untraced 0.0168, fragmented 0.0046; shape = offset 4-8 px 0.0234, offset beyond 8 px 0.0284, coverage 0.0208 |
| K5 | Joint re-tune of D34's cut and D38's addition threshold (rival features recomputed per cut) | local, a few hours | NOT ADOPTED (D40): best (cut 0.60, add 0.40) b12 0.8143, +0.0008 vs D38, CI [-0.0005, +0.0022]; flat surface |
| K6 | Stroke jumps: what the oracle's far offsets are | local, an hour | MEASURED (D41): 79% of far predicted points lie on another annotated curve; another candidate covers only 34% of the missed stretches |
| K7 | Partial twin cut: cut from each output piece the stretches (>= min_run px within tol px) it shares with a likelier piece of its window | local, hours | NOT ADOPTED (D42): every setting loses, best -0.0554 on b12; shared stretches are mostly real overlaps of annotated curves |
| K8 | Covered misses: taken (duplicate) vs imprecise (merged) | local, an hour | MEASURED (D43): taken 21%, duplicates +0.0021 at the oracle; imprecise 79%, mostly candidates merged across annotated curves |
| K9 | Split candidates where they meet another candidate (ends of shared stretches): oracle ceiling of the split pool first, then the pipeline retrained on it | ceiling about 1.5 h; pipeline a day or more | MEASURED (D44): ceiling +0.0054 (0.8916 vs 0.8863); retrain not worth it |
| K10 | Three-source union: v1-ft and R7 RowNet curves plus mask curves, selection retrained | local, about 5 h | NOT ADOPTED (D47, 2026-12-12): b12 0.7993 vs D38 0.8134, -0.0141, CI [-0.0202, -0.0082]; the second RowNet adds mostly twins |
| K11 | Selection reweighted to the test mix of scan kinds: weighted training of the window models, thresholds per kind | local, 1.5 h | NOT ADOPTED (D50, 2026-12-17): window cut +0.0004 (CI includes 0), addition -0.0027, CI [-0.0044, -0.0012] |

## 3. Submissions

| Id | Idea | Status |
|---|---|---|
| S1 | Two final picks: the best b12 candidate and a structurally different one (other tracer or network) | at the end; b12 tracks public within about 0.025 (FINDINGS F4). D36: a weaker pick adds about nothing (P of beating D34 0.000 for D33, D24, D26, D27); the second pick must be about as strong as D34 on b12. Owner 2026-12-09: pick 2 = the strongest near variant of D34 at the end (now K2c ctx, b12 0.8054); spend the days on score gains, not a weaker hedge. FINAL (owner 2026-12-20): D53 (public 0.8547) + D54 (public 0.8523); D54 replaced D52 (0.8505) |

## Closed

| Id | Idea | Outcome |
|---|---|---|
| C1 | Split curves at every junction by direction | REJECTED, D7 (val60 oracle 0.4520) |
| C2 | Long pieces per curve | ADOPTED, D8 (+0.0696 b12 oracle) |
| C3 | Ink-colour groups | ADOPTED, D10 (+0.0908 b12 oracle) |
| C4 | Length and mean-probability filter | ADOPTED, D11 (+0.0452 b12 network maps; public 0.5800 -> 0.6263) |
| C5 | Line style (ink coverage) as a grouping coordinate (was T3) | REJECTED, D12 (val60 oracle 0.7774-0.7863 vs 0.7868) |
| C6 | Binarisation threshold on network maps (was T1) | KEPT 0.15, D13 (flat at 0.10-0.15) |
| C7 | Where merges happen (was T6) | MEASURED, D14: touching curves on shared strokes, not gap links (1% apart) |
| C8 | Shared bridge chains added to groups touching both ends | REJECTED, D14 (val60 oracle 0.7825 vs 0.7868) |
| C9 | Split groups at clean shared strokes | KEPT OFF, D15 (no effect; pattern rare) |
| C10 | Colour layers for other inks inside a stroke | ADOPTED, D16 (b12 network maps +0.0289) |
