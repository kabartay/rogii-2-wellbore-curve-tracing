# Public notebooks survey

The Code tab of this competition is disabled: there are no public notebooks (checked 2026-12-02). The only
published code is the hosts' baseline, linked from the Description page. Downloaded code is read as text only and
never executed (CLAUDE.md).

| Notebook | Author | Score | What it contributes |
|---|---|---:|---|
| `asimandia/rogii-baseline-unet-2gpu-local` | hosts | about 0.42 public (notebook text); 0.44 on `val60` (Description page) | U-Net (channels 16-192, 1.56M parameters) trained on batch 1 only on 2x T4; post-processing `curves_from_mask`: threshold 0.15, skeleton, chains simplified with Douglas-Peucker, one curve per skeleton component, vertical gap linking by x offset and colour. Ported as the frozen `baseline` tracer (DESIGN D3); the U-Net architecture is reused in `wct/models/unet.py` |

## What it tells us

- The host's tracer on our network's maps scores 0.4655 on `val60` (their notebook: 0.44 on theirs), so our first
  network is at least as good as theirs; the tracer is where the large gains were (DESIGN D8, D10, D11).
- With no public notebooks, the field above 0.8 (50 teams on 2026-12-03) built their own methods; there is no
  public frontier to merge.

## After the close (read 2026-12-21)

Three notebooks were published around the deadline (`kaggle kernels list --competition rogii-2-wellbore-curve-tracing`).
They were downloaded to the ignored `refs/public_notebooks/` and read as text only; none was run, and nothing from them
is in this repository. Our result for comparison: private 0.8642 (D54), public 0.8547 (D53).

| Notebook | Author | Score | Method in brief |
|---|---|---:|---|
| `ispromashka/rogii-2-solution-writeup` (Russian) | ispromashka | public 0.9057, 28th of 725 on the public board; private not stated | U-Net with pixel embeddings (0.8376), then "row queries": K queries, each picks a column per row (softmax over the width) and a visibility, matched to curves by the Hungarian method. 4-model ensemble, mirror TTA, Viterbi decoding, a curve verifier, then a learned band refiner that corrects x(y) along a narrow strip of the scan; later 10-member ensembles with format specialists. Last step: a metric artefact ("path density") |
| `akbarfadhila/0-8904-private-rogii-2-stitchless-mask2former-s4` | Akbar Fadhila | private 0.8904, 85th of 724; public 0.8845 | Mask2Former instance segmentation (CAFormer-S36 at stride 4, plus ConvNeXt backbones; 4-backbone ensemble), inferred on the metric's own 1,600-row grid with no stitching across windows, horizontal and vertical flip TTA, 1D centreline fusion across models, and a filter for straight vertical grid lines |
| `fhjzwh/0-7832-rogii-public-verified-lab-x-fable` | naminorin | 0.7832 | Below our result; not read further |

### Against our pipeline

- **The same representation, reached earlier and pushed further.** Their row queries are our RowNet slots (DESIGN D23):
  one curve per query, an x on every row, curves that share a stroke kept apart by construction. They had it by
  30 November and built on it for three weeks; we had it on 6 December.
- **What they had that we did not:** a learned refiner of each curve's x along a strip of the scan (about +0.005 per
  step for them), Viterbi decoding of the row outputs, and ensembles of many row networks combined before decoding. Our
  largest remaining loss is the shape of paired curves (0.0713 of the oracle's 0.1137, D39), which is what a refiner
  targets. Our ensembles combined stored tracks or decoded curves (D27, D47, D49) and never gained.
- **The same lessons, measured independently:** hold-out results weighted to look like the test set (our D19, F7);
  compare inside one run and score the full pipeline, because gains before the last step vanish after it (our F9);
  repairs for "drawn but not annotated" lines fail on the annotation policy (our D11, F3); extending curves across
  window borders loses (theirs -0.024; the 0.8904 entry lost 0.061 by stitching across windows).
- **Where they differ from us:** simulating bilevel scans in augmentation lost for them (-0.0024); our D52 trained with
  redrawn palette and bilevel crops and gained, but the redraws' own share was not isolated.
- **The metric artefact.** Repeating confident row segments of a curve's path weights those rows more in the precision
  term (+0.003 public). The author calls it a lever of the metric, not of tracing quality. We record it as observed
  and would not use it.
- **File limits.** Their strongest last variants failed on the grader: more than 5,000,000 points in one well, or CSV
  files of about 16 GB and more running out of memory. Our files stayed near 95 M points in all (313-319 MB zipped)
  and `select-submit` checks the limits when it writes the file.

