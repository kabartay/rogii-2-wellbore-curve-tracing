Private Curve-PQ **0.8642**, best public 0.8547, solo entry. The code, every run and every failure are in the repo: https://github.com/kabartay/rogii-2-wellbore-curve-tracing (`docs/DESIGN.md` logs all 54 decisions with their numbers; `docs/INVESTIGATION.md` is the long version of this post).

## Results

| Submission | Batch 12 (415 held-out wells) | Public | Private |
|:---|---:|---:|---:|
| D54: D53's RowNet trained once more at half the learning rates (final pick) | 0.8591 | 0.8523 | **0.8642** |
| D53: the pretrained RowNet trained further (final pick) | 0.8606 | **0.8547** | 0.8599 |
| D52: pretrained RowNet, long training on fresh crops | 0.8511 | 0.8505 | 0.8484 |
| D48: the same pipeline on the earlier, smaller RowNet | 0.8140 | 0.7782 | 0.7961 |
| D10: our first tracer on our first U-Net's maps | 0.6058 | 0.5800 | 0.6097 |
| Host baseline's tracer on the same maps | 0.4471 | | |

All decisions were made on batch 12, which no network ever trained on. D52 was the second pick until a day before the close; D54 replaced it because it was stronger on batch 12 and in public, and it turned out best in private.

## What the metric asks for

A scan is about 1,500 px wide and up to more than 100,000 px tall, with several tracks of solid, dashed and dotted curves that cross, share strokes and sit on grids and text. Curve-PQ cuts predictions and annotations into 1,600-row windows inside a hidden evaluation zone, matches them one to one (a pair needs F of 0.5 or more, points within 4 px), and scores each window as sum of F / (pairs + half missed + half spurious). Three consequences shaped everything:

1. **Pieces under 50 px are dropped inside each window.** The host baseline writes each skeleton chain as its own piece, so on perfect pixels 13-38% of a curve vanishes before matching. Joining each curve's chains into long pieces lifted the mask oracle on batch 12 from 0.6101 to 0.6796.
2. **A curve nobody annotated costs as much as a missed one.** Annotators skip many curves that are clearly drawn, so choosing which curves to submit is half the task.
3. **Windows are scored separately.** A curve can be right in one window and wrong in the next, so the last decisions are made per window.

## The pipeline

1. **Two sources of candidate curves.**
   - A U-Net marks curve pixels; a tracer turns the map into curves by skeleton and ink colour, with one extra "colour layer" curve for every other ink found along a traced curve (curves that share a stroke usually differ in colour).
   - **RowNet**, a network that outputs curves directly: for a 512 x 1,024 crop, 32 learned curve slots each say, on every row, where their curve crosses that row or that it is absent (a transformer decoder over coarse features gives one embedding per slot, compared with the pixel features of each row). Curves that cross or share a stroke land in different slots by construction. With perfect outputs this form scores 0.9761 on batch 12. Crops are joined into whole curves, and inference is averaged with a mirrored pass.
2. **Choose whole curves.** A gradient-boosted classifier gives each candidate the chance that the metric pairs it (length, map probability, colour, position, scan type, and decoder statistics such as slot presence), trained out of fold by well. RowNet and U-Net candidates get separate thresholds, and of two candidates tracing the same rows, the likelier is kept.
3. **Decide per 1,600-row window.** Two more classifiers work on parts of curves: one cuts weak windows of kept curves, the other adds back windows of dropped curves that are likely paired.

The network that made the final picks is a ResNet-34d encoder pretrained on ImageNet (timm), a U-Net decoder and 4 transformer layers, 26.26 M parameters. It trained on crops drawn fresh from all 5,498 wells of batches 1-11 in every round, with 15% of colour crops redrawn as palette scans and 15% as black-and-white scans, on one rented L40: 3.6 h for D52, 7.3 h more for D53, 6 h more at half the learning rates for D54. Everything after training (tracing, decoding, the classifiers, scoring) ran on an Apple M3 Max.

## How every change was judged

- **One validation set, never trained on:** all 415 wells of batch 12, scored with the competition's own `metric.py`. The selection models are trained on batch 12 too, so their scores are always out of fold by well and thresholds are chosen outside a 60-well screen.
- **Adoption rule:** the 95% interval of a paired bootstrap of the per-well gain must lie above zero. Most ideas failed it.
- **Weighted to the test set:** test holds 57% RGB, 18% palette and 19% black-and-white TIFFs; batch 12 holds 79%, 6% and 7.5%. Early on, a colour-layer gain of +0.029 on batch 12 gave +0.006 in public, and the palette scans explained it. From then on every comparison was also reported weighted to the test mix of scan types.
- **Ceiling first:** before building an idea, measure what perfect execution would gain. Three ideas ended there; two (the per-window steps) were built because their ceilings were large.

![Batch 12, public and private score of every submitted step](https://raw.githubusercontent.com/kabartay/rogii-2-wellbore-curve-tracing/main/docs/figures/progress.png)

## Where the score came from

| Step | Gain on batch 12 |
|:---|---:|
| Long pieces per curve (mask oracle) | +0.0696 |
| Ink-colour groups (mask oracle) | +0.0908 |
| Drop short, faint curves; then colour layers; then a learned curve classifier | 0.6058 to 0.7038 |
| RowNet with its own classifier | 0.7555 (+0.0517), 0.7613 with the mirrored pass |
| RowNet and U-Net candidates in one pool, twins removed | +0.0234 |
| Fine-tuned RowNet, separate thresholds per source | +0.0113 |
| Cut kept curves per window | +0.0084 |
| Add parts of dropped curves per window | +0.0090 |
| Pretrained RowNet trained long on fresh and redrawn crops (D52) | +0.0371 |
| The same network trained further (D53) | +0.0095 |

Late in the competition, only a stronger network moved the score. The selection steps keep about half of a large raw gain from a new network and none of a small one: D54's network decoded better than D53's on its own (+0.0038) and tied with it after selection (-0.0015, interval [-0.0050, +0.0022]). Held-out loss did not rank the networks either: D53 had a higher loss than D52 and scored better.

![Batch 12 score by scan type for D48, D52 and D53](https://raw.githubusercontent.com/kabartay/rogii-2-wellbore-curve-tracing/main/docs/figures/scan_types.png)

Palette and black-and-white scans were 38% of test and scored about 0.12 below RGB with the earlier network. With the pretrained network and redrawn crops the gap halved (palette 0.06 and black-and-white 0.04 below RGB on D53). D52 changed the encoder, the data volume and the redraws at once, so the gain is not attributed to one of them.

## What did not help

All measured on the 415 wells, all recorded with their intervals in the repo:

- Splitting curves at junctions by direction (log curves zigzag, so their own spikes look like junctions).
- Smoothing RowNet's x positions (the jumps are real detail), or snapping points to the ink centre (annotations do not sit on it).
- Cutting stretches that two output curves share (best -0.0554: they are mostly real overlaps).
- A wider RowNet on the same crops (-0.0101), a second RowNet in the pool (-0.0141), RowNets averaged as weights or outputs (+0.0014, interval includes zero).
- Re-tuning the window thresholds together (flat surface), more context features for the window classifier, and selection models reweighted to the test scan mix.
- Splitting candidates where they meet another candidate: the ceiling was only +0.0054, so it was never built.

## What the private board said

| Run | Batch 12 | Weighted to test | Public | Private |
|:---|---:|---:|---:|---:|
| D52 | 0.8511 | 0.8357 | 0.8505 | 0.8484 |
| D53 | 0.8606 | 0.8481 | 0.8547 | 0.8599 |
| D54 | 0.8591 | 0.8481 | 0.8523 | 0.8642 |

- Batch 12 landed within 0.006 of the private score for all three final candidates, closer than the public board did.
- D53 and D54 tied on batch 12 and swapped order between public (D53 ahead by 0.0024) and private (D54 ahead by 0.0043). Picking both members of a tie, rather than a weaker but different hedge, kept the better one either way.
- Private was above public on every scored submission except D52.

## What we would do differently

The write-ups published at the close show where the 0.89-0.92 entries went further:

- **The per-row representation earlier.** A 0.9057 public entry used the same idea as RowNet (one query per curve, a column chosen on every row) by 30 November; we had it on 6 December and spent the first week on a pixel tracer.
- **A learned refiner of each curve's x along a strip of the scan.** Our largest remaining loss was the shape of curves already paired (0.0713 of the 0.1137 that perfect selection still lost), which is what such a refiner targets.
- **Ensembles combined before decoding.** We only combined stored tracks or decoded curves, and that never gained.
- **Window-aligned inference.** A 0.8904 private entry ran Mask2Former directly on the metric's 1,600-row grid with no stitching across windows.

## Thanks

To the hosts for the baseline notebook (`asimandia/rogii-baseline-unet-2gpu-local`; its post-processing is ported as our reference tracer) and for publishing the metric with a native kernel. The idea that curves sharing pixels need one output each comes from LineFormer (Lal et al., ICDAR 2023). The pretrained encoder comes from timm (Apache 2.0). We read, as text only, the public write-up of another team (github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition) during the competition, and the notebooks by ispromashka and Akbar Fadhila after the close. All code in the repo is our own; no competition data is in it.
