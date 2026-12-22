# Investigation: what we tried, how we judged it, and why it stayed or went

State on 2026-12-21, after the close. This is the readable account of the whole entry. The exact numbers,
commands and run names of every decision are in [DESIGN.md](DESIGN.md) (D1 to D54), the measured facts in
[FINDINGS.md](FINDINGS.md) (F1 to F10), and the idea backlog in [IDEAS.md](IDEAS.md).

## 1. Where we stand

- Private scores of the final picks: D54 **0.8642** and D53 0.8599 (D52, the pick D54 replaced, 0.8484).
- Best public score 0.8547 (D53), rank 152 of 696 on 2026-12-20 at 09:03 UTC. The top is 0.9192, rank 50 is 0.8919
  and rank 100 is 0.868.
- Final picks, ticked by the owner: D53 (public 0.8547, b12 0.8606) and D54 (public 0.8523, b12 0.8591).
- On batch 12 (b12, our validation set of 415 wells) D53 scores 0.8606, D52 0.8511 and D48 0.8140.
- D52 to D54 share one network design, a pretrained encoder trained on 16 times more crops than D48's network; D53 and
  D54 continue D52's training (section 9).

## 2. How every idea is judged

| Rule | Why |
|---|---|
| The competition's own `metric.py` is the only scorer (D2) | No surrogate metric can mislead us |
| b12 is never trained on; all 415 wells are scored (D4) | The hosts recommend it; the batches look alike in the annotation census |
| A change is adopted only if the 95% interval of its per-well gain on b12 lies above zero (paired bootstrap over wells, D5) | Per-well scores vary widely, so a difference of means alone proves little |
| Every comparison is also reported with b12 weighted to the test set's mix of scan types (D19) | Test has 57% RGB, 18% palette and 19% bilevel scans; b12 has 79%, 6% and 7.5% (F7) |
| Classifier scores on b12 are always out of fold by well, and thresholds are chosen on wells outside the 60-well screen | The selection models are trained on b12 itself |
| Before building something, measure its ceiling with an oracle | Several ideas were dropped because even perfect execution gained too little (D31, D37, D44) |
| An idea that loses is recorded with its numbers | So it is not tried twice |

Public scores have followed b12 closely once the scan mix is taken into account: D38 scores 0.7827 on b12 weighted to
the test mix and 0.7780 in public (F8).

## 3. Stage one: tracing curves from a pixel map (2 to 5 December)

The hosts' baseline is a U-Net that marks curve pixels, followed by a tracer that turns the map into polylines. Our
first network was at least as good as theirs, so the early gains came from the tracer.

| Idea | How it was tested | Outcome | Why |
|---|---|---|---|
| Hosts' tracer on our maps (D3) | b12 | 0.4471, the reference | |
| Write each curve as a few long pieces (D8, F1) | b12, perfect pixels | ADOPTED, +0.0696 | The metric drops every piece under 50 px inside a window; the baseline wrote thousands of short pieces per curve |
| Split curves at junctions by direction (D7) | 60-well screen, perfect pixels | REJECTED, 0.4520 | Log curves zigzag, so their own spikes look like junctions |
| Group a merged curve's parts by ink colour (D10, F2) | b12, perfect pixels | ADOPTED, +0.0908 | Half of the merged pairs differ clearly in colour |
| Drop short and faint curves (D11, F3) | b12, network maps | ADOPTED, +0.0452; public 0.5800 to 0.6263 | The network's errors were mostly extra curves nobody annotated: short and faint |
| Line style (dashed, dotted) as a grouping cue (D12) | 60-well screen | REJECTED | Same-colour pairs do differ in style, but grouping by it did not raise the score |
| Other binarisation thresholds (D13) | 60-well screen | KEPT 0.15 | Flat between 0.10 and 0.15, worse elsewhere |
| Bridge and split rules for shared strokes (D14, D15) | 60-well screen | REJECTED or kept off | Curves that share a stroke form one blob; skeleton rules cannot separate them (F5) |
| Colour layers: an extra curve for every other ink along a traced curve (D16, D17, F6) | b12 | ADOPTED, +0.0289 then +0.0072 | The scan still shows each ink even where the mask is one blob |
| No colour layers on palette scans (D18, F7) | b12 by scan type, then public | ADOPTED | The layer gain did not transfer to public (+0.0057); on palette scans the layers lost 0.034 |
| A learned classifier that keeps or drops each traced curve (D20) | b12, out of fold | ADOPTED, 0.7038; public 0.6646 | 24 features of length, probability, colour and position separate real curves better than two thresholds |
| More training wells, another seed, averaged maps for the U-Net (D21, D22) | b12 through the full pipeline | NOT ADOPTED, 0.6973 to 0.7041 against 0.7038 | The pixel network was no longer the limit of this pipeline |

## 4. Stage two: RowNet, a network that outputs curves directly (6 to 8 December)

A pixel map cannot say which curve a pixel belongs to. RowNet has 32 curve slots; for every row of a crop, each slot
says where its curve crosses that row or that it is absent. With perfect outputs this form reaches 0.9761 on b12.

| Idea | How it was tested | Outcome | Why |
|---|---|---|---|
| RowNet with its own curve classifier and mirrored inference (D23) | b12, out of fold | ADOPTED, 0.7613; public 0.6999 | Curves sharing a stroke come out as separate slots |
| Smoothing RowNet's x positions (D23) | b12 | REJECTED, 0.6307 and 0.5463 | The jumps are mostly real detail of the logs |
| RowNet and U-Net curves in one pool, with twin suppression (D24) | b12 | ADOPTED, 0.7847; public 0.7341 | The two sources find different curves; without suppression the duplicates cancel the gain |
| Stricter decoding settings (D25) | b12 through the pipeline | NOT ADOPTED, 0.7830 | The classifier already removes what stricter decoding removes |
| 1.5 times the wells at the same number of crops (D26) | b12 through the pipeline | NOT ADOPTED, 0.7767 | Memory limited the crop count, so more wells meant fewer crops each |
| Merging the stored outputs of two RowNets (D27) | b12 through the pipeline | NOT ADOPTED, 0.7745 | Averaging stored tracks breaks curves into fragments |
| Snapping curves to the ink centre (D28) | b12 | NOT ADOPTED, -0.0010 and worse with wider windows | The annotations do not sit on the ink centre |
| Wider joins between crops, 16 px (D29) | b12 through the pipeline | Not adopted alone (+0.0034, interval touches zero); used in D33 | 96.5% of track ends were already joined |
| Fine-tuning RowNet on fresh crops (D30) | b12 through the pipeline | Not adopted alone (+0.0016); used in D33 | The gain before selection (+0.0219) was absorbed by the selection steps |

## 5. Stage three: choosing what to submit (8 to 13 December)

Oracle measurements showed that the pool of candidate curves held much more than the pipeline kept: removing the
kept curves that the metric never pairs was worth +0.0259 (D31), and perfect choice per window reaches 0.8863 (D37).

| Idea | How it was tested | Outcome | Why |
|---|---|---|---|
| Separate thresholds for RowNet and U-Net curves, with D29 and D30 (D33) | b12 | ADOPTED, 0.7960, +0.0113; public 0.7487 | 64% of kept U-Net curves were wrong against 25% of RowNet's (D32) |
| Cut each kept curve per 1,600-row window with a second classifier (D34) | b12 | ADOPTED, 0.8044, +0.0084; public 0.7585 | The metric scores windows separately, and a curve can be right in one window and wrong in the next |
| More context features for that classifier (D35) | b12 | NOT ADOPTED, +0.0010 | The classifier's ranking improved but the score did not |
| Add parts of dropped curves per window (D38) | b12 | ADOPTED, 0.8134, +0.0090; public 0.7780 | 3,601 dropped curves are paired somewhere (D37) |
| Re-tune cut and addition thresholds together (D40) | b12 | NOT ADOPTED, +0.0008; submitted once as a second pick, public 0.7759 | The score surface is flat |
| Cut stretches that two output curves share (D42) | b12 | NOT ADOPTED, best -0.0554 | Shared stretches are mostly real overlaps of annotated curves |
| Split candidates where they meet another candidate (D44) | Oracle on b12 | Not built: ceiling +0.0054 | Too little even if done perfectly |
| A wider RowNet (D46) | b12 through the pipeline | NOT ADOPTED, 0.8033, -0.0101 | Wider on the same 22,500 crops overfits |
| Three sources in one pool (D47) | b12 through the pipeline | NOT ADOPTED, 0.7993, -0.0141 | The second RowNet adds mostly duplicates |
| A second fine-tune of RowNet (D48) | b12 through the pipeline, then public | A tie with D38 (+0.0006); public 0.7782; second final pick | Its errors differ more from D38's than a re-tuned D38's do |
| Averaged RowNets, as weights or as outputs (D49) | b12 through the pipeline | NOT ADOPTED, 0.8149, +0.0014, interval includes zero | +0.0054 before selection, absorbed again |
| Selection models and thresholds reweighted to the test mix of scan types (D50) | b12, plain and weighted to the test mix | NOT ADOPTED: window cut +0.0004, addition -0.0027 | The models already know the scan type; the weak scans need better candidates, not another threshold |
| The same network on Kaggle (D51) | Held-out loss | FAILED: killed at round 97 of 300, most likely out of host memory | The smoke test checked memory only for the first rounds |
| A pretrained RowNet trained long on fresh crops, with palette and bilevel redraws (D52) | b12 through the pipeline, then public | ADOPTED, 0.8511, +0.0371 over D48; public 0.8505 | Palette and bilevel scans gained most (0.708 to 0.786, 0.698 to 0.807) |
| The same network trained further (D53) | b12 through the pipeline, then public | ADOPTED, 0.8606, +0.0095; public 0.8547; first final pick | Its held-out loss was higher than D52's (1.521 against 1.494), yet every scan type gained |
| Trained once more at half the learning rates (D54) | b12 through the pipeline, then public | NOT ADOPTED, 0.8591, -0.0015; public 0.8523; second final pick | The raw gain (+0.0038) was absorbed by selection; as strong as D53 and stronger than D52, so it replaced D52 as the second pick |

What a second final pick is worth was measured too (D36): a weaker pick adds nothing however different it is; only a
pick about as strong as the first one helps.

## 6. What limits the score now

| Measurement | Result | Consequence |
|---|---|---|
| Perfect selection from the current candidates (D37) | 0.8863 on b12 | The top 50 cannot be reached by selection alone |
| Where that oracle still loses 0.1137 (D39) | 0.0713 in the shape of paired curves, 0.0210 in covered but unpaired curves, 0.0168 in curves no candidate traces, 0.0046 in fragments | The candidates themselves must get better |
| What the shape errors are (D41, D43) | 79% of far-off points lie on another annotated curve; most covered misses are candidates merged across curves | The network confuses neighbouring curves; it does not miss ink |
| How much training data RowNet saw | 22,500 crops of about 600,000 available | The network both underfits and lacks data (held-out loss 1.630, training loss 1.358) |
| Score by scan type (F8) | D48: RGB 0.8270, palette 0.7082, bilevel 0.6979; D53: 0.8638, 0.8047, 0.8276 | Palette and bilevel scans are 38% of test and cost the most, though the gap halved with D52 |
| The same crops redrawn in another format (2026-12-17) | RowNet's loss rises from 1.456 (RGB) to 1.738 as palette and 2.508 as bilevel; narrowing alone adds 0.020 | The format itself hurts, not the content of those wells |

Recent selection and decoding changes (D35, D40, D42, D44, D47, D49, D50) each gained about nothing. The network was
the lever left, and D52 confirmed it: a stronger network gained +0.0371 on b12 through the same selection steps.

## 7. Ideas from outside, and what we did with them

**Another team's public write-up** (github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition,
Apache-2.0, best public 0.7996, read as text only):

- Their largest steps were a stronger network (+0.0236 public) and choosing between two networks per window
  (+0.0173 public). We did not build a per-window choice between networks; every way of combining two RowNets
  (D27, D47, D49) lost or tied against the best single one.
- Their later experiments (ROG01 to ROG36), mostly repairs, gained at most +0.0009 public each: global path assignment (-0.0001),
  graph and transformer grouping of fragments (-0.0001, -0.0004), faint-ink recovery (-0.005), a detector of
  shared strokes (decoder 0.689 against 0.809), a learned selector among repairs (no edits made), special handling of
  palette and bilevel scans at inference (no change), adapting on test predictions (collapse to 0.536). We leave
  all of these out. Many match our own dead ends (D7, D14, D15, D28, D42, D44).
- Their second network is also weaker on scans that are not RGB.

**A second public repository** (github.com/Gloria-Deng/rogii-wellbore-curves-recognition, public 0.7514): pixel
embeddings with a push loss between neighbouring curves, and a decoder that links runs. It scores below our
pipeline and is built for a kind of network we do not use. Nothing taken.

**A general plan from a language model**, pasted by the owner. Assessed point by point:

| Suggestion | Status here |
|---|---|
| Tune on the real metric; work in aligned 1,600-row windows; ignore unannotated zones; count missed, spurious and merged curves | Done (D2, D34, D38, D9, D39) |
| Train on all other batches with batch 12 held out, never mixing crops of one well | Done (D4) |
| Learn each curve's identity from the polylines | Done as RowNet (D23) |
| A learned scorer of candidate paths, trained on real matches | Done (D20, D23, D24, D34, D38) |
| Combine models that work differently | Done for RowNet with the U-Net (D24); similar networks did not help (D27, D47, D49) |
| Smooth curves; split at junctions | Tested and rejected (D23, D7) |
| Put the decoder ahead of the network | Contradicted by section 6 |
| Viterbi or flow decoders, tangent and distance outputs, grid-suppression channel, synthetic logs | Not tried; each needs its own training run, and the public write-up above found the decoder variants to lose |
| Scan-type-aware handling | Taken up in training (redrawn crops, D52), not at inference; reweighting the selection lost (D50) |
| Domain knowledge from the hosts' products | Checked; nothing usable for the metric |

**Notebooks published at the close** (read 2026-12-21; [PUBLIC_NOTEBOOKS.md](PUBLIC_NOTEBOOKS.md)): a public 0.9057
entry used the same per-row representation as RowNet, reached three weeks earlier, and added a learned refiner of each
curve's x and ensembles decoded together; a private 0.8904 entry used Mask2Former on the metric's 1,600-row windows.

## 8. Published work considered

[LITERATURE.md](LITERATURE.md) lists the papers read. The one that shaped the design is LineFormer (overlapping
instance masks for line charts): curves that share pixels need one output per curve, which is what colour layers
(D16) do in the tracer and what RowNet's slots do in the network.

## 9. Last run, 2026-12-19

`wct-rows-v3-final` (D54) trained D53's network on at half the rates on a rented L40 (about USD 12 of credit). Held-out
loss fell to 1.484 (D53 1.521) and the raw decode rose by +0.0038 on b12 (CI includes zero), but through the full
pipeline b12 is 0.8591 against D53's 0.8606: -0.0015, CI [-0.0050, +0.0022]. Not adopted. Submitted as the last upload, it scored
0.8523 public, between D53 (0.8547) and D52 (0.8505); it replaced D52 as the second pick.

## 10. Lessons

1. Read the metric first. The single largest early gain (+0.0696) came from one line of it: pieces under 50 px are dropped.
2. Measure the ceiling before building. Oracles ended three ideas early and pointed at two that paid off (D34, D38).
3. A gain before selection is not a gain. Five network or decoding improvements were absorbed by the selection steps.
4. Weight validation to the test set. Scan storage explained most of the gap between b12 and the public score.
5. A smoke test must run at the real run's size, and a long run needs its memory watched beyond the first rounds (D51).
6. Watch a rented machine's first hour: a stalled download costs as much as training.
7. Held-out loss does not rank networks for this metric; only the full pipeline on b12 does (F9).
8. Let the job script delete a rented machine once its outputs are copied and checked: D53's machine idled 2 h after
   training, D54's chain deleted it within a minute.
