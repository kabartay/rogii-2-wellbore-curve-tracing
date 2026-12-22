<p align="center">
  <img src="docs/assets/logo.svg" alt="A scanned well log on the left becomes separately traced curves on the right" width="520">
</p>

<h1 align="center">ROGII Wellbore curves recognition</h1>

<p align="center">Turning scanned well logs back into data, one traced curve at a time.</p>

<p align="center">
  <a href="https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing"><img src="https://img.shields.io/badge/Kaggle-competition-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle competition"></a>
  <img src="https://img.shields.io/badge/private%20Curve--PQ-0.8642-2ea44f" alt="Private Curve-PQ 0.8642">
  <img src="https://img.shields.io/badge/public%20Curve--PQ-0.8547-2ea44f" alt="Public Curve-PQ 0.8547">
  <img src="https://img.shields.io/badge/batch%2012%20Curve--PQ-0.8606-2ea44f" alt="Batch 12 Curve-PQ 0.8606">
  <a href="https://doi.org/10.34740/kaggle/w/135126"><img src="https://img.shields.io/badge/DOI-10.34740%2Fkaggle%2Fw%2F135126-blue" alt="Writeup DOI 10.34740/kaggle/w/135126"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-blue" alt="Licence: Apache 2.0"></a>
  <br>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-network-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/types-mypy%20strict-informational" alt="Types: mypy strict">
  <img src="https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black" alt="Lint: ruff">
  <img src="https://img.shields.io/badge/architecture-layer%20rule%20tested-informational" alt="Architecture: layer rule tested">
</p>

A personal entry to the Kaggle competition
[ROGII Wellbore curves recognition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing):
turn scanned well logs back into data by tracing every printed curve as a polyline.

A well log is a very long, narrow scan (about 1,500 px wide, up to more than 100,000 px tall) with several tracks
of solid, dashed and dotted curves that cross, wrap at the track edge, and sit on grids, text and fills. For each
of 1,000 test wells the submission returns the curves as lists of `[x, y]` points. **Curve-PQ** scores them per
1,600-row window inside a hidden evaluation zone: one predicted curve must follow one annotated curve within
4 px, and split, merged or invented curves cost. The competition closed on 2026-12-20 at 23:00 UTC.

The picture above is a drawing made for this repository. It is not a competition scan and not a ROGII mark.

> **Final result (2026-12-21).** Private score **0.8642** (D54), the better of the two final picks; D53 scored
> 0.8599 private. Private rank: not yet recorded. Best public score 0.8547 (D53). Batch 12, never trained on: 0.8606
> (D53) and 0.8591 (D54).
>
> The big step, from 0.7782 to 0.8505, came from a RowNet with a pretrained encoder, trained longer on fresh crops,
> some of them redrawn as palette or black-and-white scans (D52). Training it further gave D53. A third round (D54)
> tied with D53 on batch 12; it became the second pick because it beat D52 on batch 12 and in public, and it scored
> highest in private. D52, the pick it replaced, scored 0.8484 private.

The solution writeup on Kaggle, [One slot per curve: RowNet and per-window selection](https://www.kaggle.com/w/135126)
(DOI [10.34740/kaggle/w/135126](https://doi.org/10.34740/kaggle/w/135126)), tells the story in about 1,700 words;
its text is [docs/WRITEUP.md](docs/WRITEUP.md). See [Citation](#citation) to cite it.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [How it is scored](#how-it-is-scored)
- [Where the score is lost](#where-the-score-is-lost)
- [What did not work](#what-did-not-work)
- [Lessons](#lessons)
- [Setup](#setup)
- [Reproduce the submission](#reproduce-the-submission)
- [Commands](#commands)
- [Validation](#validation)
- [Code quality](#code-quality)
- [Compute](#compute)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)
- [Citation](#citation)

## Results

Curve-PQ, higher is better. Batch 12 scores use classifiers trained out of fold by well. D numbers are the
decisions in [docs/DESIGN.md](docs/DESIGN.md). Newest first: a row starting with "+" adds to the row below it. The two
final picks are marked.

| Step | Batch 12 | Public | Private |
|---|---:|---:|---:|
| The same RowNet trained once more, at half the learning rates (D54, **final pick**) | 0.8591 | 0.8523 | **0.8642** |
| The same RowNet trained further (D53, **final pick**) | 0.8606 | **0.8547** | 0.8599 |
| The D38 pipeline on a pretrained RowNet, trained longer on fresh crops (D52) | 0.8511 | 0.8505 | 0.8484 |
| The D38 pipeline on a second fine-tune (D48) | 0.8140 | 0.7782 | 0.7961 |
| + parts of dropped curves added per window (D38) | 0.8134 | 0.7780 | 0.7939 |
| + each kept curve cut per depth window (D34) | 0.8044 | 0.7585 | 0.7736 |
| + fine-tuned RowNet, thresholds per source (D33) | 0.7960 | 0.7487 | 0.7644 |
| RowNet and mask curves together (D24) | 0.7847 | 0.7341 | 0.7568 |
| RowNet, a per-row curve network, with its own classifier (D23) | 0.7613 | 0.6999 | 0.7143 |
| + colour layers and a curve classifier (D20) | 0.7038 | 0.6646 | 0.6957 |
| + length and probability filter (D11) | 0.6509 | 0.6263 | 0.6580 |
| Colour-group tracer (D10) | 0.6058 | 0.5800 | 0.6097 |
| Host baseline's tracer on our U-Net's maps | 0.4471 | | |

On batch 12, D52 beats D48 by 0.0371 (95% CI [+0.0296, +0.0451]) and D53 beats D52 by 0.0095 (CI [+0.0036, +0.0147]).
D54 against D53 is -0.0015 (CI [-0.0050, +0.0022]): a tie, so D54 was not adopted, but it is stronger than D52 on
batch 12 (0.8591 against 0.8511) and in public (0.8523 against 0.8505), so it replaced D52 as the second pick. In
private, D54 scored 0.8642, D53 0.8599 and D52 0.8484: a tie on batch 12 really was a tie, and either order could
have come out.

## How it works

```mermaid
flowchart TB
    scan["Scanned well log<br/>about 1,500 px wide, up to 100,000 px tall"]
    subgraph find ["Step 1: Find candidate curves"]
        direction LR
        unet["U-Net<br/>which pixels are curve"] --> tracer["Tracer<br/>skeleton, ink colour, colour layers"]
        rownet["RowNet<br/>32 curve slots, x on every row"] --> join["Join crops<br/>into whole curves"]
    end
    scan --> unet
    scan --> rownet
    tracer --> pool["Pool of candidates"]
    join --> pool
    subgraph choose ["Step 2: Choose whole curves"]
        direction LR
        clf["Curve classifier<br/>chance the metric pairs it"] --> twins["Drop twins<br/>found by both sources"]
    end
    pool --> clf
    subgraph refine ["Step 3: Decide per 1,600-row window"]
        direction LR
        cut["Cut weak parts<br/>of kept curves"] --> add["Add good parts<br/>of dropped curves"]
    end
    twins --> cut
    add --> out["submission.csv.zip"]
```

1. **Two ways to find curves.** A U-Net marks curve pixels, and a tracer turns them into curves by ink colour.
   RowNet predicts, for up to 32 curves in a crop, the x position on every row, so it can follow curves that cross
   or share a stroke. Their candidates are pooled.
2. **Select.** Annotators did not trace every curve, and a curve they skipped costs points. A gradient-boosted
   classifier gives each candidate the chance that the metric pairs it. Twins from the two sources are reduced to one.
3. **Work per window.** The metric scores 1,600-row windows separately, so two more classifiers decide per window:
   which parts of kept curves to cut, and which parts of dropped curves to add back.

Every change is measured on held-out wells with the competition's own `metric.py`. On the Mac its Rust kernel is
compiled from the published `metric_native.rs` and used only after the metric's own self-test passes.

### RowNet

A pixel map cannot say which curve a pixel belongs to. RowNet can, because each curve gets its own slot.

```mermaid
flowchart LR
    crop["Crop<br/>512 x 1,024 px"] --> trunk["Convolutional trunk"]
    trunk --> fine["Pixel features<br/>every 2 px"]
    trunk --> coarse["Coarse features<br/>every 16 px"]
    slots["32 learned curve slots"] --> att["Transformer decoder"]
    coarse --> att
    att --> emb["One embedding per curve"]
    emb --> match{"Compare with<br/>every pixel of a row"}
    fine --> match
    match --> x["x of the curve on that row"]
    match --> absent["or: curve is absent"]
```

The first RowNets (D23 to D48) learned their trunk from scratch, on 16 times fewer crops. The networks behind D52 to D54 keep
the slots and use a ResNet-34d encoder pretrained on ImageNet with a U-Net decoder and 4 transformer layers
(26.26 M parameters), trained on crops drawn fresh from batches 1 to 11 in every round, 15% of colour crops redrawn as
palette and 15% as black-and-white scans.

## How it is scored

```mermaid
flowchart LR
    pred["Predicted curves"] --> clip["Clip to the hidden<br/>evaluation zone"]
    truth["Annotated curves"] --> clip
    clip --> win["Split into<br/>1,600-row windows"]
    win --> drop["Drop pieces<br/>under 50 px"]
    drop --> f["F of every pair<br/>points within 4 px"]
    f --> pair["Match one to one<br/>a pair needs F of 0.5 or more"]
    pair --> s["Window score<br/>sum of F / (pairs + half missed + half spurious)"]
```

A well's score is the mean over its windows that hold an annotated curve, and the leaderboard is the mean over wells.
Two consequences shaped the pipeline: a predicted curve that nobody annotated costs as much as a missed one, and a
curve can be right in one window and wrong in the next.

## Where the score is lost

By scan type, on batch 12. Palette and bilevel scans are rare in batch 12 and common in the test set.

| Scan type | Batch 12 wells | Share of test | D48 | D52 | D53 |
|---|---:|---:|---:|---:|---:|
| RGB | 329 | 57% | 0.8270 | 0.8553 | 0.8638 |
| RGBA | 30 | 5% | 0.8804 | 0.9055 | 0.9065 |
| Palette (about 24 colours) | 25 | 18% | 0.7082 | 0.7861 | 0.8047 |
| Bilevel (black and white) | 31 | 19% | 0.6979 | 0.8067 | 0.8276 |
| All of batch 12 | 415 | | 0.8140 | 0.8511 | 0.8606 |
| Weighted to the test mix | | | 0.7829 | 0.8357 | 0.8481 |
| Public | | | 0.7782 | 0.8505 | 0.8547 |
| Private | | | 0.7961 | 0.8484 | 0.8599 |

From D48 to D53 most of that gap closed: palette scans went from 0.12 to 0.06 below RGB, bilevel from 0.13 to 0.04.
D52 changed the encoder, the amount of data and the redrawn crops at once, so the gain is not attributed to one of
them. They are still the weakest. What is left is in the shape of the curves:
with perfect selection from the D38 candidates, b12 reaches 0.8863, and 79% of the far-off points of the paired
curves lie on another annotated curve (D37, D41). The full account is in [docs/INVESTIGATION.md](docs/INVESTIGATION.md).

## What did not work

Each was measured on all 415 wells of batch 12 and is recorded with its interval in [docs/DESIGN.md](docs/DESIGN.md).

| Idea | Decision | Result on batch 12 |
|---|---|---|
| Split curves at junctions by direction | D7 | 0.4520 on the mask oracle (val60), against 0.6365 |
| A running median over RowNet's x positions | D23 | always lost (0.6307 and 0.5463); the jumps are real detail |
| Snap curves to the ink centre | D28 | -0.0010; the annotations do not sit on the ink centre |
| Cut stretches that two curves share | D42 | best -0.0554 |
| A wider RowNet on the same crops | D46 | -0.0101, CI [-0.0172, -0.0038] |
| Two RowNets in one pool, or averaged | D47, D49 | -0.0141, CI [-0.0202, -0.0082]; +0.0014, CI [-0.0027, +0.0053] |
| Selection reweighted to the test scan mix | D50 | addition -0.0027, CI [-0.0044, -0.0012] |
| Training D53's network further | D54 | -0.0015, CI [-0.0050, +0.0022] |

A network gain that survives the selection steps is the exception: five network or decoding gains before selection
were absorbed by them ([docs/FINDINGS.md](docs/FINDINGS.md), F9).

## Lessons

1. Read the metric first. The largest early gain (+0.0696) came from one line of it: pieces under 50 px are dropped.
2. Measure the ceiling before building. Oracles ended three ideas early and pointed at the two window steps that paid.
3. A gain before selection is not a gain, and held-out loss does not rank networks. Only the full pipeline on batch 12
   decides.
4. Weight validation to the test set. Scan storage explained most of the early gap between batch 12 and public.
5. Let the job script delete a rented machine once its outputs are copied and checked.

More in [docs/INVESTIGATION.md](docs/INVESTIGATION.md), section 10.

## Setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), the [Kaggle CLI](https://github.com/Kaggle/kaggle-api)
with the competition rules accepted, and Rust (`rustc`) for the native metric. The validation batch and the annotation
files take about 11 GB; the test scans are needed as well for a submission.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
uv pip install --python .venv/bin/python -e .

scripts/data/download.sh AGENTS.md metric.py metric_native.rs sample_submission.csv \
    train_curves_ train_manifest.csv train_images_b12/ train_masks_b12/
.venv/bin/python -m wct build-native-metric
.venv/bin/python -m wct doctor
```

## Reproduce the submission

These steps rebuild D53, the best public score. The U-Net trains on Kaggle (2x T4) and RowNet on one L40 GPU;
everything after that ran on an Apple M3 Max. Seeds are fixed in the presets in [wct/kernel/config.py](wct/kernel/config.py). Training on a GPU is not
bit-for-bit repeatable, so retrained weights give close, not identical, scores.

**1. Train the networks.** Pre-trained weights are not published: the competition data may not be redistributed, and
the weights are trained on it.

```bash
.venv/bin/python -m wct build-kernel --preset full         --slug wct-full          # U-Net, maps of b12 and test
.venv/bin/python -m wct build-kernel --preset rows_v3_long --slug wct-rows-v3-long  # RowNet, first stage
.venv/bin/python -m wct build-kernel --preset rows_v3_more --slug wct-rows-v3-more  # RowNet, from its weights
kaggle kernels push -p build/kernels/wct-full
scripts/kaggle/fetch_output.sh wct-full          # into runs/kernels/wct-full
```

RowNet trains for about 3.6 h, then about 7.3 h more, on an L40: longer than Kaggle's GPUs allow in one session. Each
folder runs on a rented GPU machine with [scripts/brev/rows_job.sh](scripts/brev/rows_job.sh), whose header lists the
steps; the second stage starts from the first stage's `rownet.pt`. Copy each `rownet.pt` to
`runs/kernels/<slug>/`. [scripts/brev/final_chain.sh](scripts/brev/final_chain.sh) is the unattended version used for
D54: it also predicts on the rented GPU, copies the outputs back, checks them, deletes the machine and runs steps 2 to 4.

The kernel owner is set in `wct/adapters/kernel_builder.py` and `scripts/kaggle/fetch_output.sh`.

**2. Find candidate curves** on batch 12, where the classifiers are trained. Without an Apple GPU, the
`-mps-` in the folder and run names becomes `-cpu-` (or the device given with `--device`).

```bash
TRACER=colour_agglo_100_m1000_cl_hw9_nb_np
DECODE=(--presence 0.5 --min-rows 8 --max-dx 16 --max-step 100)
ROWNET=rownet_p050_dx16_r8_s100__wct-rows-v3-more-mps-flip-tracks

.venv/bin/python -m wct evaluate --tracer $TRACER --source probs:runs/kernels/wct-full/prob_b12 --set b12
.venv/bin/python -m wct predict-rows --weights runs/kernels/wct-rows-v3-more/rownet.pt --set b12 --flip
.venv/bin/python -m wct decode-rows --tracks runs/kernels/wct-rows-v3-more-mps-flip/tracks_b12 --set b12 "${DECODE[@]}"
```

**3. Train and score the selection models** (about 2 h). A third argument names another run to compare with; the
default is the RowNet run itself.

```bash
scripts/models/selection_b12.sh ${ROWNET}_b12__b12 union_v3m_dx16
```

**4. Write the test submission.** Needs the test scans: `scripts/data/download.sh test_images_`.

```bash
.venv/bin/python -m wct submit-file --tracer $TRACER --source probs:runs/kernels/wct-full/prob_test
.venv/bin/python -m wct predict-rows --weights runs/kernels/wct-rows-v3-more/rownet.pt --set test --flip
.venv/bin/python -m wct decode-rows --tracks runs/kernels/wct-rows-v3-more-mps-flip/tracks_test --set test "${DECODE[@]}"
.venv/bin/python -m wct union-runs ${ROWNET}_test__test ${TRACER}__wct-full-prob_test__test --name union_v3m_dx16__test

M=runs/models/union_v3m_dx16__b12
.venv/bin/python -m wct select-submit --run union_v3m_dx16__test --source probs:runs/kernels/wct-full/prob_test \
    --model $M.pkl --keep 0.25 --keep-mask 0.30 --twin-overlap 0.5 \
    --window-model ${M}__window_r025_m030.pkl --window-keep 0.5 \
    --add-model ${M}__add_new_r025_m030.pkl --add-keep 0.3
```

The last command writes `submissions/<run>.csv.zip`, reads it back and checks every id and limit. 
[scripts/models/v3_long_test_zip.sh](scripts/models/v3_long_test_zip.sh) runs this step after the U-Net's test curves exist
(`scripts/models/v3_long_test_zip.sh 3 wct-rows-v3-more union_v3m_dx16 0.3`). For D52, use `wct-rows-v3-long`, the
name `union_v3l_dx16` and `--add-keep 0.4`; for D48, `wct-rows-v1-ft2`, `union_ft2_dx16` and `--add-keep 0.3`.

## Commands

`python -m wct <command> --help` lists every option.

| Command | What it does |
|---|---|
| `doctor`, `build-native-metric`, `check-metric` | data on disk, compiled metric, annotation against itself (must be 1.0) |
| `evaluate` | trace and score a well set from masks or probability maps |
| `build-kernel` | write a Kaggle GPU kernel folder from a preset |
| `predict-rows` | RowNet on a well set, locally; `--blend-with` averages several networks |
| `decode-rows` | RowNet output to curves, scored or as a test run |
| `union-runs` | pool the curves of several runs |
| `submit-file`, `select-submit` | write a checked submission zip, without or with the selection models |
| `compare` | paired bootstrap between two scored runs |
| `merge-tracks`, `gcp` | earlier experiments: merge RowNet outputs, train on a GCP VM |

Analyses are in `scripts/analysis/`; each file's header says what it measures and how to run it. Runs are stored in
`runs/<name>/` (`meta.json`, `traced.jsonl`, `scores.json`); `evaluate` and `submit-file` resume where they stopped.

## Validation

- **`b12`**: every well of batch 12 (415, all scorable), never trained on by the networks. Decisions are made here.
- **`val60`**: the host baseline's 60-well sample of batch 12, kept out of threshold choices. The host's published
  score on it is 0.44.
- **Adoption rule**: the 95% interval of a paired bootstrap over wells must lie above zero on `b12`.
- **Public score**: lower than batch 12 on every submission, by 0.025 to 0.06 until D48 and by under 0.01 from D52
  on. The test set holds a different mix of scan types, so `compare` also reports every difference weighted to that
  mix; for D52 to D54 the public score lies 0.004 to 0.015 above that weighted figure.
- **Private score**: within 0.006 of batch 12 for D52 to D54 (0.8484, 0.8599 and 0.8642 against 0.8511, 0.8606 and
  0.8591), and above the public score on every scored submission except D52.

```mermaid
flowchart LR
    idea["Idea"] --> ceiling["Measure its ceiling<br/>with perfect choices"]
    ceiling -->|too small| drop["Drop it,<br/>record the number"]
    ceiling -->|worth it| build["Build it"]
    build --> score["Score all 415 wells<br/>of batch 12"]
    score --> ci{"95% interval<br/>above zero?"}
    ci -->|no| drop
    ci -->|yes| adopt["Adopt,<br/>then ask before submitting"]
```

## Code quality

Clean architecture with the dependency rule enforced by a test; `mypy --strict`; ruff with docstring
(Google), annotation and blind-except rules; typed error hierarchy with messages that name the well or file.

```bash
.venv/bin/ruff check wct tests scripts && .venv/bin/ruff format --check wct tests scripts
.venv/bin/mypy wct scripts
.venv/bin/python -m pytest -q
```

## Compute

| Work | Where | Cost |
|---|---|---|
| U-Net (`wct-full`) and the first RowNets (D23 to D48) | Kaggle, 2x T4 | 2.5 to 5.3 GPU h a run, within the free quota |
| Pretrained RowNets: D52, D53, D54 | One rented L40 (NVIDIA Brev, startup credit) | about USD 7, 20 and 12 (estimates) |
| Tracing, decoding, selection models, scoring, submission files | Apple M3 Max | |

The Kaggle run of the pretrained RowNet failed at round 97 of 300, most likely out of host memory (D51); that is why
D52 to D54 trained on a rented GPU.

## Repository layout

```mermaid
flowchart LR
    interfaces["interfaces<br/>command line"] --> adapters["adapters<br/>files, metric, runs"]
    adapters --> application["application<br/>use cases, ports"]
    application --> domain["domain<br/>curves, zones, statistics"]
    tracing["tracing<br/>pixel map to curves"] --> domain
    models["models<br/>U-Net, RowNet"] --> domain
    kernel["kernel<br/>Kaggle entry points"] --> models
```

Arrows point at what a layer may import; the main ones are shown, and a test enforces the full rule.

```
wct/domain        curves, zones, submission limits, statistics, Tracer interface (numpy only)
wct/tracing       pixel maps and RowNet output to curves; features for the selection models
wct/models        U-Net and RowNet: networks, losses, training, inference (torch)
wct/kernel        Kaggle GPU entry points and run presets
wct/application   use cases (evaluate, compare, pool, select, submit) and their ports
wct/adapters      files, scans, official metric, run store, trained classifiers, submission zip, kernel builder
wct/interfaces    command line
scripts/          data download, kernel output, rented GPU jobs, selection training, analyses
tests/            unit tests and the layer rule
openspec/         specifications and changes
docs/             competition, data, architecture, design log, submission, ideas, findings, handoffs
```

## Documentation

- [docs/COMPETITION.md](docs/COMPETITION.md): task, metric, rules, timeline
- [docs/DATA.md](docs/DATA.md): measured data facts
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, ports, where code goes
- [docs/DESIGN.md](docs/DESIGN.md): plan, decisions, every result
- [docs/SUBMISSION.md](docs/SUBMISSION.md): how a submission is made
- [docs/IDEAS.md](docs/IDEAS.md): ranked ideas with estimated gains and status
- [docs/INVESTIGATION.md](docs/INVESTIGATION.md): every idea, how it was judged, and why it was adopted or rejected
- [docs/FINDINGS.md](docs/FINDINGS.md): measured results worth a write-up
- [docs/WRITEUP.md](docs/WRITEUP.md): the Kaggle solution writeup ([published](https://www.kaggle.com/w/135126)); its figures come from `scripts/writeup/make_figures.py`
- [docs/LITERATURE.md](docs/LITERATURE.md): related work
- [docs/PUBLIC_NOTEBOOKS.md](docs/PUBLIC_NOTEBOOKS.md): published code (only the hosts' baseline)
- `docs/HANDOFF_<date>.md`: state, running jobs and next steps for the next session; the latest is
  [docs/HANDOFF_2026-12-20.md](docs/HANDOFF_2026-12-20.md)
- [CLAUDE.md](CLAUDE.md): working rules for this repository
- [openspec/](openspec/README.md): current specs; every change is archived (the last eight on 2026-12-20)

## Licences and data

Code: Apache 2.0 ([LICENSE](LICENSE)). The competition data is for non-commercial use only and may not be
redistributed; none of it is in this repository. The `baseline` tracer is a port of the post-processing in the
host's baseline notebook (`asimandia/rogii-baseline-unet-2gpu-local`); the metric is the hosts' `metric.py`,
loaded from the downloaded competition files. timm, which provides the ResNet-34d encoder of D52 to D54, is Apache 2.0; the encoder starts from timm's ImageNet
weights.

## Citation

```bibtex
@article{mukharbek_organokov_2026,
  title={One slot per curve: RowNet and per-window selection},
  url={https://www.kaggle.com/w/135126},
  DOI={10.34740/KAGGLE/W/135126},
  journal={Kaggle},
  publisher={Kaggle},
  author={Mukharbek Organokov},
  year={2026}
}
```
