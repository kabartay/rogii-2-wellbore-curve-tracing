# Data

Measured facts about the competition files. Rules and metric: [COMPETITION.md](COMPETITION.md). Numbers are
MEASURED unless labelled otherwise; the command that produced them is named.

## Files and size

12,843 files, 112.3 GB (`kaggle competitions files`, 2026-12-02):

| Part | Files | Size |
|---|---|---|
| `train_images_b01` ... `b12` | 5,913 (500 per batch; b08, b10 499; b12 415) | 7.1-8.6 GB per batch, 5.3 GB for b12 |
| `train_masks_b01` ... `b12` | 5,913 | 0.27-0.37 GB per batch |
| `test_images_01`, `test_images_02` | 500 + 500 | 6.8 + 6.1 GB |
| top level (12 `train_curves_bNN.csv`, `train_manifest.csv`, `sample_submission.csv`, `metric.py`, `metric_native.rs`, `AGENTS.md`) | 17 | 5.0 GB |

Local copy (`data/raw`, not in git): all csv files, `train_images_b12`, `train_masks_b12`, and since
2026-12-03 both test image folders (1,000 scans, 12.0 GB on disk; every sample-submission id has a scan). The hosts' Kaggle
Datasets serve byte-identical files (`cmp` on one scan and one mask of b12, 2026-12-02).

Downloading: the competition endpoint returned HTTP 429 for every request after about 300 files in a few
minutes and kept doing so for over 5 minutes; the dataset endpoint still served. `scripts/data/download.sh`
tries the dataset copy first.

## Annotation census

`scripts/analysis/annotation_census.py`, all 12 batches, 2026-12-02:

| | Value |
|---|---|
| Wells | 5,913; every well has at least one annotated curve |
| Curves per well | median 4 (5 in b02, b08), 95th percentile 22 in every batch, maximum 95 (b08); none over 300 |
| Curves with at least one gap | 42-48% per batch |
| Zone rectangles per well | median 2-3 |
| Zone depth range | median 40,214 (b12) to 52,886 rows (b02) |
| Wells with an annotated piece over the 2,000,000 px submission limit | 6 (b01 1, b03 1, b08 3, b12 1) |

The batches look alike on every line above; b12 (the validation batch) has slightly shorter zones and fewer
gapped curves.

## Wrap-around traces

One b12 well (1,650 x 20,407 px): annotated curve 2 is one piece of 40,098 points and 2,771,805 px
whose largest steps are horizontal jumps of about 220 px. The curve leaves the track at one edge and the
annotator continued it at the other (scale wrap). Such a trace could not even be submitted (piece-length limit),
so `check-metric` leaves these wells out of the self-score. Five more wells have such pieces (census above).
How the metric treats a wrap: the jump is resampled every pixel like any segment, so a prediction that omits
the horizontal jump loses that share of recall on the annotated curve.

## Metric checks

- The annotation scored against itself gives 1.000000 on `val60` (60 of 60 wells scored) and on b12 (414 of
  415; that well left out as above). `python -m wct check-metric --set b12`: 13 s with the native kernel.
- The native kernel built on the Mac from `metric_native.rs` (rustc 1.97.1) passes the metric's own
  `_native_selftest()`.

## Network maps (`wct-full` v1)

`runs/kernels/wct-full/` (not in git), fetched 2026-12-03 with `scripts/kaggle/fetch_output.sh wct-full`: `unet.pt`,
415 b12 maps, 1,000 test maps, `run.json`, the kernel log; 7.1 GB. Maps are uint8 PNG, values under 16 stored as 0
(`PROB_FLOOR`), compression level 1.

Spurious curves on these maps (`scripts/analysis/spurious.py`, `colour_agglo_100_m1000`, 100 b12 wells, 4,027
predicted curves inside scored windows, 2026-12-03):

| Quantile | Length, mostly paired (1,170) | Length, mostly spurious (2,857) | Mean probability, paired | Mean probability, spurious |
|---|---|---|---|---|
| 10% | 2,255 | 168 | 224 | 156 |
| 50% | 11,113 | 899 | 243 | 219 |
| 90% | 101,261 | 6,257 | 251 | 243 |

## Submission files

`python -m wct submit-file` output (2026-12-03): rows are one JSON cell per well. With `colour_agglo_100_m1000`:
74k curves, 44M points, median cell 0.38 MB, largest 4.2 MB (Python's csv reader needs its field limit raised),
174 MB zipped. With the curve filter (D11): 17.8k curves, 35M points, 137 MB zipped; 2 wells empty.

## Scan kinds (2026-12-03)

TIFF storage mode, header only (`ImageSource.kind`; `python -m wct compare` uses it for D19):

| Set | Wells | RGB | RGBA | Palette (P) | Bilevel (1) | Grey (L) |
|---|---|---|---|---|---|---|
| b12 | 415 | 329 | 30 | 25 | 31 | 0 |
| test | 1,000 | 569 | 51 | 184 | 192 | 4 |

Palette scans hold about 23 distinct colours (12 b12 samples); RGB scans hold 4 to 2,890, so the pixel count alone
does not identify a palette scan.
