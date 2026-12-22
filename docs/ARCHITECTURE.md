# Architecture

Clean architecture. Dependencies point inwards only; `tests/test_architecture.py` fails the build if a module
imports an outer layer, or if an inner package imports a third-party package outside its allowance (domain and
application: numpy; tracing: numpy, scipy, scikit-image; models: numpy, scipy, torch, timm; kernel: numpy, torch,
pandas, PIL).

```
interfaces  ──►  adapters  ──►  application  ──►  domain  ◄──  tracing
(CLI)            (files,         (use cases,       (curves,       (pixel map -> curves;
                  metric,         ports)            zones,         ships in the Kaggle
                  runs, pools)                      limits,        kernel with domain)
                                                    stats,
                                                    Tracer ABC)  ◄──  models ◄── kernel
                                                                     (torch)     (Kaggle entry point;
                                                                                  ships with domain, models)
```

## Layers

### `wct/domain`: entities and pure rules

| Module | Contents |
|---|---|
| `curves.py` | `Curve` (read-only pieces separated by gaps; JSON form with `null`; length, longest piece, y span), `parse_curves`, `encode_curves` (compact JSON, whole pixels) |
| `zone.py` | `Zone` (rectangles, inclusive bounds as the metric clips) |
| `limits.py` | `SubmissionLimits.fit`: keeps the 300 longest curves, refuses wells that break the point, coordinate or piece-length limit |
| `stats.py` | `paired_bootstrap` -> `PairedComparison` (A - B over common wells, 95% CI, wins and losses) |
| `tracer.py` | `Tracer` ABC: `trace(prob, image) -> list[Curve]` |
| `well.py` | `SolutionRow` (id, curves JSON, zone JSON), `TracedWell` (id, curves JSON, count, seconds) |
| `errors.py` | `WctError` and `AnnotationError`, `SubmissionError`, `ConfigurationError`, `DataNotFoundError`, `RunConflictError`, `ResultStoreError`, `MetricError`; each also derives from the nearest built-in |
| `types.py` | `FloatArray`, `IntArray`, `ByteArray`, `BoolArray`, `JsonValue` |

### `wct/tracing`: pixel map to curves

| Module | Contents |
|---|---|
| `skeleton.py` | `SkeletonGraph`: skeleton pixels in raster order, 8-neighbour edges, degree, components, chains (runs between junctions) |
| `baseline.py` | `BaselineTracer` + `BaselineConfig`: the host baseline's tracer, ported step for step (DESIGN D3); frozen |
| `junction.py` | `JunctionTracer` + `JunctionConfig`: junction clusters (connectors, shallow-crossing bridges), end pairing, crossings, colour joins, long pieces per curve. Key `component_paths` is the reference tracer (D8) |
| `colour.py` | `ink_colour` (darkest pixel within 2 px along a curve), `agglomerate_by_colour` (size-weighted colour groups with a minimum group size; D10) |
| `filters.py` | `curve_mean_probability`, `FilteredTracer` + `CurveFilterConfig`: wraps any tracer and drops curves under a minimum length or mean map probability (D11) |
| `linking.py` | `GapLinker`: vertical gap linking of fragments into ordered tracks |
| `registry.py` | `TracerRegistry`, `REGISTRY` (`baseline`; `colour_agglo_100_m1000` for the mask oracle; `colour_agglo_100_m1000_f3000_p200` for network maps; every earlier variant kept for its runs); refuses duplicate keys |

A new tracer is a new module implementing `Tracer` plus a `REGISTRY` key; variants of a tracer are new keys
with another config, so every run name points at fixed code.

### `wct/application`: use cases and ports

`ports.py`:

| Port | Purpose | Implemented by |
|---|---|---|
| `ImageSource` | RGB scans by well id | `adapters.images.TiffImages` |
| `ProbabilitySource` | curve-probability maps by well id | `adapters.images.MaskProbabilities` (annotation oracle), `PngProbabilities` (kernel output) |
| `Annotations` | named well sets, solution rows | `adapters.annotations.CsvAnnotations` |
| `Scorer` | per-well Curve-PQ | `adapters.metric.OfficialMetric` |
| `RunStore` | run settings, traced wells, scores | `adapters.results.JsonRunStore` |
| `TaskMap` | serial or parallel map over wells | `adapters.parallel.SerialTaskMap`, `ProcessTaskMap` |
| `SubmissionFile` | test ids, write and read back `id,curves` rows | `adapters.submission.CsvZipSubmission` |
| `CurveTable` | feature rows of a well's curves | `adapters.curve_model.ScanCurveTable`, `adapters.row_tracks.RowTrackTable`, `adapters.curve_tables.UnionCurveTable` |
| `CurveScorer` | chance that a curve is paired (D20) | `adapters.curve_model.BoostedCurveScorer` |
| `TwinCover` | cover between the sources of a union run (D24) | `adapters.curve_tables.UnionCurveTable` |
| `WindowCut` | kept curves cut per depth window (D34) | `adapters.window_cut.BoostedWindowCut` |
| `WindowAdd` | dropped candidates' parts added per depth window after the cut (D38) | `adapters.window_add.BoostedWindowAdd` |

`evaluate.py`: `TraceJob` (picklable: load, trace, fit limits, encode one well), `evaluate` (resumable per well;
a run directory holds one `RunSettings`, a clash raises `RunConflictError`), `summarize`, `compare`.
`trace_wells` is the resumable tracing loop both use cases share.

`submission.py`: `predict_test` (traces the sample-submission ids into run `<tracer>__<source>__test`),
`write_submission` (one row per sample id, then reads the file back through `check_rows`: ids once, cells parse,
limits).

### `wct/adapters`: the outside world

- `layout.py`: `DataLayout` (paths under `data/raw` or a Kaggle mount; batch of a well from the manifest).
- `annotations.py`: well sets `b01` ... `b12` and `val60` (the host's 60-well sample of batch 12).
- `images.py`: TIFF scans as RGB, masks as 0/255 probability.
- `metric.py`: imports the competition's `metric.py` by path; on platforms without its embedded kernel it binds
  the kernel compiled from `metric_native.rs` (`native_metric.py`) and keeps it only if `_native_selftest()`
  passes.
- `results.py`: `runs/<run>/meta.json`, `traced.jsonl` (appended and fsynced per well; a torn last line is
  ignored), `scores.json`.
- `parallel.py`: spawn-based process pool.
- `submission.py`: `CsvZipSubmission` (`submission.csv` inside a zip, test ids from `sample_submission.csv`).
- `kernel_builder.py`: writes `build/kernels/<slug>/script.py` (the shipped sources as an embedded deterministic
  tar with its sha256 and the git commit) and `kernel-metadata.json` (private, GPU, internet only
  when a pretrained encoder is downloaded, the hosts'
  datasets). Refuses uncommitted changes under `wct/`.

### `wct/models` and `wct/kernel`: the network (runs on Kaggle)

- `models/unet.py` (the host's architecture, 1,558,337 parameters by default), `crops.py` (crops near curves
  and uniform inside the zone; pixels outside the zone are `IGNORE`), `loss.py` (masked weighted BCE + Dice),
  `train.py` (flips, brightness, AdamW, one-cycle, AMP), `infer.py` (overlapping tiles, centres kept).
- RowNet (per-row curve slots, D23): `rownet.py` (the network), `rownet_encoder.py` (the same slots on a pretrained
  timm encoder), `row_targets.py` (crops and targets), `row_loss.py`, `row_train.py` (epochs over crops in memory),
  `row_stream.py` (rounds of fresh crops), `row_decode.py` and `row_infer.py` (slot tracks, flip averaging),
  `row_blend.py` (several networks as one).
- `kernel/run_rows.py` (RowNet runs) and `kernel/row_rounds.py` (crops cut in the background while it trains).
- `kernel/config.py` (`KernelConfig`, `RowKernelConfig`, all presets; b12 can never be a training batch),
  `data.py` (finds the hosts' datasets under `/kaggle/input`, crops per well in worker processes),
  `run.py` (crops -> train -> `unet.pt`, `prob_b12/*.png`, `prob_test/*.png`, `run.json`).

### `wct/interfaces`

`cli.py`: every command is listed in the README. A `WctError` prints one line
and exits with status 2.

## Where new code goes

| Work | Place |
|---|---|
| New tracer or linking rule | `wct/tracing/<name>.py` + `REGISTRY` key |
| New probability source (network output files) | `wct/adapters/` implementing `ProbabilitySource` |
| Network, loss, training | `wct/models` (torch stays out of `domain` and `tracing`) |
| What a kernel run does | `wct/kernel`; presets in `wct/kernel/config.py` |
| One-off analysis | `scripts/analysis/`, numbers into `docs/DATA.md` or `docs/DESIGN.md` |
