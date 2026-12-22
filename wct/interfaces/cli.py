"""``python -m wct <command>``: data checks, tracing runs, scoring and comparisons.

Every ``WctError`` is reported in one line with exit status 2.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer, ScanCurveTable
from wct.adapters.curve_tables import curve_table_from_settings, twin_cover_from_settings
from wct.adapters.gcp_vm import RowsVm, VmSpec
from wct.adapters.images import MaskProbabilities, PngProbabilities, TiffImages
from wct.adapters.kernel_builder import build_kernel
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME, build_native_metric
from wct.adapters.parallel import ProcessTaskMap, SerialTaskMap
from wct.adapters.results import JsonRunStore
from wct.adapters.row_tracks import RowTrackTable, row_sources_from_settings
from wct.adapters.submission import CsvZipSubmission
from wct.adapters.window_add import ADD_FEATURE_NAMES, BoostedWindowAdd
from wct.adapters.window_cut import BoostedWindowCut
from wct.application.evaluate import RunSettings, TraceJob, compare, evaluate
from wct.application.ports import ProbabilitySource, TaskMap
from wct.application.selection import SelectJob, select_curves
from wct.application.submission import predict_test, write_submission
from wct.application.union import union_wells
from wct.domain.curves import encode_curves, parse_curves
from wct.domain.errors import ConfigurationError, WctError
from wct.domain.limits import SubmissionLimits
from wct.domain.stats import kind_weights
from wct.domain.well import TracedWell
from wct.kernel.config import PRESETS
from wct.tracing.registry import REGISTRY
from wct.tracing.row_stitch import StitchConfig
from wct.tracing.window_features import WINDOW_FEATURE_NAMES

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WCT_DATA", REPO / "data" / "raw"))
RUNS = REPO / "runs"
SUBMISSIONS = REPO / "submissions"
NATIVE = REPO / "build" / "native" / LIBRARY_NAME


def _metric(layout: DataLayout, n_jobs: int) -> OfficialMetric:
    return OfficialMetric(layout.file("metric.py"), NATIVE, n_jobs=n_jobs)


def _source(name: str, layout: DataLayout) -> ProbabilitySource:
    if name == "masks":
        return MaskProbabilities(layout)
    if name.startswith("probs:"):
        return PngProbabilities(Path(name.removeprefix("probs:")))
    raise ConfigurationError(f"unknown probability source {name!r}; known: masks, probs:<folder of PNG maps>")


def _tasks(workers: int) -> TaskMap:
    return SerialTaskMap() if workers <= 1 else ProcessTaskMap(workers)


def cmd_doctor(_: argparse.Namespace) -> int:
    """Prints where the data is, which batches are on disk, and whether the metric runs natively."""
    layout = DataLayout(DATA)
    print(f"data root  {DATA}")
    for name in ("metric.py", "sample_submission.csv", "train_manifest.csv"):
        print(f"{name:22s} {'ok' if (DATA / name).exists() else 'MISSING'}")
    for b in range(1, 13):
        batch = f"b{b:02d}"
        images = (
            len(list((DATA / f"train_images_{batch}").glob("*.tif")))
            if (DATA / f"train_images_{batch}").exists()
            else 0
        )
        masks = (
            len(list((DATA / f"train_masks_{batch}").glob("*.png"))) if (DATA / f"train_masks_{batch}").exists() else 0
        )
        csv_ok = (DATA / f"train_curves_{batch}.csv").exists()
        print(f"{batch}  csv {'ok' if csv_ok else '--'}  images {images:4d}  masks {masks:4d}")
    metric = _metric(layout, 1)
    print(f"metric kernel  {'native' if metric.native else 'pure Python (run build-native-metric)'}")
    return 0


def cmd_build_native_metric(_: argparse.Namespace) -> int:
    """Compiles the metric kernel for this machine and checks it with the metric's self-test."""
    layout = DataLayout(DATA)
    path = build_native_metric(layout.file("metric_native.rs"), NATIVE.parent)
    metric = _metric(layout, 1)
    print(f"{path}: {'self-test passed' if metric.native else 'not loaded'}")
    return 0 if metric.native else 2


def cmd_check_metric(args: argparse.Namespace) -> int:
    """Scores a set's annotation against itself: every scored well must get 1.0.

    Annotations that could not be submitted (a piece beyond the length limit) are listed and left out.
    """
    layout = DataLayout(DATA)
    annotations = CsvAnnotations(layout)
    ids = annotations.well_set(args.set)
    rows = annotations.solution(ids)
    limit = SubmissionLimits().max_piece_length
    too_long = [r.well_id for r in rows if any(c.longest_piece > limit for c in parse_curves(r.curves, r.well_id))]
    rows = [r for r in rows if r.well_id not in too_long]
    scores = _metric(layout, args.jobs).score_per_well(rows, {r.well_id: r.curves for r in rows})
    values = [v for v in scores.values() if v is not None]
    bad = [w for w, v in scores.items() if v is not None and v < 1.0 - 1e-12]
    print(
        f"{args.set}: {len(values)} of {len(ids)} wells scored, mean {sum(values) / len(values):.6f}, "
        f"below 1: {bad}; left out (annotated piece over {limit:g} px): {too_long}"
    )
    return 0 if not bad else 2


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Traces a well set with a tracer and a probability source, then scores it."""
    layout = DataLayout(DATA)
    source = _source(args.source, layout)
    settings = RunSettings(tracer=args.tracer, source=source.name, well_set=args.set)
    tag = source.name.replace("probs:", "").replace("/", "-")
    run = args.run or f"{args.tracer}__{tag}__{args.set}" + (f"__n{args.limit}" if args.limit else "")
    job = TraceJob(TiffImages(layout), source, REGISTRY.create(args.tracer), SubmissionLimits())

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            print(f"  traced {done} / {total}", flush=True)

    summary = evaluate(
        run, settings, CsvAnnotations(layout), job, _tasks(args.workers), _metric(layout, args.jobs),
        JsonRunStore(RUNS), limit=args.limit, progress=progress,
        only=source.well_ids() if isinstance(source, PngProbabilities) else None,
    )  # fmt: skip
    print(
        f"{summary.run}: Curve-PQ {summary.score:.4f} over {summary.n_scored} of {summary.n_wells} wells; "
        f"{summary.mean_curves:.1f} curves and {summary.mean_seconds:.1f} s per well"
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Paired bootstrap of run A minus run B over their common scored wells, plain and weighted to test (D19)."""
    store = JsonRunStore(RUNS)
    c = compare(store, args.run_a, args.run_b)
    print(
        f"A {args.run_a}: {c.mean_a:.4f}  B {args.run_b}: {c.mean_b:.4f}  over {c.n} wells\n"
        f"A - B = {c.delta:+.4f}, 95% CI [{c.ci_low:+.4f}, {c.ci_high:+.4f}]; A better on {c.wins}, worse on {c.losses}"
    )
    if args.plain:
        return 0
    layout = DataLayout(DATA)
    images = TiffImages(layout)
    wells = sorted(set(store.scores(args.run_a)) & set(store.scores(args.run_b)))
    weights = kind_weights({w: images.kind(w) for w in wells}, (images.kind(w) for w in layout.test_ids()))
    t = compare(store, args.run_a, args.run_b, weights)
    print(
        f"weighted to the test scan kinds: A {t.mean_a:.4f}  B {t.mean_b:.4f}  "
        f"A - B = {t.delta:+.4f}, 95% CI [{t.ci_low:+.4f}, {t.ci_high:+.4f}]"
    )
    return 0


def cmd_submit_file(args: argparse.Namespace) -> int:
    """Traces every test well and writes ``submissions/<run>.csv.zip`` (uploading it is a separate, approved step)."""
    layout = DataLayout(DATA)
    source = _source(args.source, layout)
    tag = source.name.replace("probs:", "").replace("/", "-")
    run = args.run or f"{args.tracer}__{tag}__test"
    submission = CsvZipSubmission(layout, SUBMISSIONS / f"{run}.csv.zip")
    limits = SubmissionLimits()
    job = TraceJob(TiffImages(layout), source, REGISTRY.create(args.tracer), limits)

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  traced {done} / {total}", flush=True)

    store = JsonRunStore(RUNS)
    traced = predict_test(run, args.tracer, source.name, submission, job, _tasks(args.workers), store, progress)
    summary = write_submission(traced, submission, limits)
    size = submission.path.stat().st_size / 1e6
    print(
        f"{submission.path}: {summary.n_rows} rows ({summary.empty_rows} empty), {summary.n_curves} curves, "
        f"{summary.n_points} points, {size:.1f} MB; checked"
    )
    print(
        "upload (owner's go first): kaggle competitions submit -c rogii-2-wellbore-curve-tracing "
        f'-f {submission.path} -m "..."'
    )
    return 0


def cmd_select_submit(args: argparse.Namespace) -> int:
    """Keeps a traced test run's curves that the curve model expects to be paired, then writes a checked zip (D20)."""
    layout = DataLayout(DATA)
    store = JsonRunStore(RUNS)
    traced = store.traced(args.run)
    model = Path(args.model)
    name = f"{args.run}__{model.stem}_k{round(args.keep * 100):03d}"
    name += f"_o{round(args.twin_overlap * 100):03d}" if args.twin_overlap < 1 else ""
    name += f"_m{round(args.keep_mask * 100):03d}" if args.keep_mask is not None else ""
    name += f"_w{round(args.window_keep * 100):03d}" if args.window_model else ""
    name += f"_a{round(args.add_keep * 100):03d}" if args.add_model else ""
    submission = CsvZipSubmission(layout, SUBMISSIONS / f"{name}.csv.zip")
    probabilities = _source(args.source, layout)
    scan = ScanCurveTable(TiffImages(layout), probabilities)
    settings = store.settings(args.run)
    table, names = curve_table_from_settings(settings, scan)
    twins = twin_cover_from_settings(settings) if args.twin_overlap < 1 else None
    column = -1
    if args.keep_mask is not None:
        if "src_rownet" not in names:
            raise ConfigurationError(f"--keep-mask needs a union run; {args.run} has no src_rownet feature")
        column = names.index("src_rownet")
    scorer = BoostedCurveScorer.load(model, names)
    window_cut = None
    if args.window_model:
        window_scorer = BoostedCurveScorer.load(Path(args.window_model), names + WINDOW_FEATURE_NAMES)
        window_cut = BoostedWindowCut(window_scorer, args.window_keep)
    window_add = None
    if args.add_model:
        if window_cut is None or settings.get("decoder") != "union":
            raise ConfigurationError("--add-model needs --window-model and a union run")
        add_scorer = BoostedCurveScorer.load(Path(args.add_model), names + ADD_FEATURE_NAMES)
        rows = row_sources_from_settings(settings)
        window_add = BoostedWindowAdd(window_cut, add_scorer, args.add_keep, rows, probabilities)
    job = SelectJob(table, scorer, args.keep, twins, args.twin_overlap, args.keep_mask, column, window_cut, window_add)

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"  selected {done} / {total}", flush=True)

    kept = select_curves(traced, job, _tasks(args.workers), progress)
    summary = write_submission(kept, submission, SubmissionLimits())
    before = sum(t.n_curves for t in traced.values())
    size = submission.path.stat().st_size / 1e6
    print(
        f"{submission.path}: {summary.n_rows} rows ({summary.empty_rows} empty), {summary.n_curves} of {before} "
        f"curves kept, {summary.n_points} points, {size:.1f} MB; checked"
    )
    print(
        "upload (owner's go first): kaggle competitions submit -c rogii-2-wellbore-curve-tracing "
        f'-f {submission.path} -m "..."'
    )
    return 0


def cmd_decode_rows(args: argparse.Namespace) -> int:
    """Decodes a RowNet kernel's slot tracks into a stored run; scores b12 / val60, or writes a test zip (N4)."""
    import time

    layout = DataLayout(DATA)
    folder = Path(args.tracks)
    cfg = StitchConfig(presence=args.presence, max_dx=args.max_dx, smooth=args.smooth, max_step=args.max_step)
    tag = f"p{round(args.presence * 100):03d}_dx{args.max_dx:g}_r{args.min_rows}"
    tag += f"_m{args.smooth}" if args.smooth > 1 else ""
    tag += f"_s{args.max_step:g}" if args.max_step > 0 else ""
    name = f"rownet_{tag}__{folder.parent.name}-{folder.name}__{args.set}"
    ids = layout.test_ids() if args.set == "test" else CsvAnnotations(layout).well_set(args.set)
    decoder = RowTrackTable(folder, cfg, args.min_rows)
    traced: dict[str, TracedWell] = {}
    for k, well in enumerate(ids):
        t0 = time.time()
        decoded, _ = decoder.decode(well)
        kept = [c.curve for c in decoded]
        traced[well] = TracedWell(well, encode_curves(kept), len(kept), time.time() - t0)
        if (k + 1) % 100 == 0:
            print(f"  decoded {k + 1} / {len(ids)}", flush=True)
    store = JsonRunStore(RUNS)
    store.open(
        name,
        {
            "decoder": "rownet",
            "tracks": str(folder),
            "presence": args.presence,
            "max_dx": args.max_dx,
            "min_rows": args.min_rows,
            "smooth": args.smooth,
            "max_step": args.max_step,
        },
    )
    for traced_well in traced.values():
        store.add_traced(name, traced_well)
    if args.set == "test":
        submission = CsvZipSubmission(layout, SUBMISSIONS / f"{name}.csv.zip")
        summary = write_submission(traced, submission, SubmissionLimits())
        size = submission.path.stat().st_size / 1e6
        print(f"{submission.path}: {summary.n_rows} rows, {summary.n_curves} curves, {size:.1f} MB; checked")
        print(
            "upload (owner's go first): kaggle competitions submit -c rogii-2-wellbore-curve-tracing "
            f'-f {submission.path} -m "..."'
        )
        print(f"stored as run {name} (for select-submit with a RowNet curve model)")
        return 0
    rows = CsvAnnotations(layout).solution(sorted(traced))
    scores = _metric(layout, args.jobs).score_per_well(rows, {w: t.curves for w, t in traced.items()})
    store.save_scores(name, scores)
    valid = [v for v in scores.values() if v is not None]
    per_well = sum(t.n_curves for t in traced.values()) / max(len(traced), 1)
    print(f"{name}: Curve-PQ {sum(valid) / len(valid):.4f} over {len(valid)} wells; {per_well:.1f} curves per well")
    return 0


def cmd_predict_rows(args: argparse.Namespace) -> int:
    """Writes RowNet slot tracks on this machine from a kernel's ``rownet.pt``, as the kernel would (IDEAS R6).

    The network's size is read from the kernel's ``run.json`` next to the weights. The output folder holds the same
    ``<id>.npz`` files as a kernel's ``tracks_<set>``, so ``decode-rows`` reads it unchanged; ``predict_<set>.json``
    beside it records the weights' sha256, device, flip and timing.
    """
    import hashlib
    import json
    import subprocess
    from dataclasses import asdict

    import torch

    from wct.kernel.config import RowKernelConfig
    from wct.kernel.run_rows import load_blend, scan_paths, write_tracks

    weights = Path(args.weights)
    sources = [weights, *map(Path, args.blend_with)]
    for path in sources:
        if not path.is_file():
            raise ConfigurationError(f"no RowNet weights at {path}")
    if len(sources) > 1 and not args.out:
        raise ConfigurationError("--blend-with needs --out: the tracks belong to no single kernel")
    run_json = weights.parent / "run.json"
    model = (
        RowKernelConfig.from_dict(json.loads(run_json.read_text())["config"]).model
        if run_json.is_file()
        else RowKernelConfig().model
    )
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    suffix = f"{device}{'-flip' if args.flip else ''}"
    out = Path(args.out) if args.out else RUNS / "kernels" / f"{weights.parent.name}-{suffix}" / f"tracks_{args.set}"
    paths = scan_paths(args.set, str(DATA), args.limit)
    net = load_blend(sources, model, args.blend).to(device).eval()
    print(f"{len(paths)} scans -> {out} on {device}, flip {args.flip}", flush=True)
    seconds = write_tracks([(net, device)], paths, out, args.flip)
    git = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, capture_output=True, text=True)
    record = {
        "weights": str(weights),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "blend": args.blend if len(sources) > 1 else None,
        "blend_with": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources[1:]},
        "model": asdict(model),
        "set": args.set,
        "limit": args.limit,
        "scans": len(paths),
        "device": device,
        "flip": args.flip,
        "torch": torch.__version__,
        "git_sha": git.stdout.strip(),
        "seconds": seconds,
    }
    (out.parent / f"predict_{args.set}.json").write_text(json.dumps(record, indent=2))
    print(f"{out}: {len(paths)} tracks files in {seconds:.0f} s ({seconds / max(len(paths), 1):.2f} s per scan)")
    return 0


def cmd_merge_tracks(args: argparse.Namespace) -> int:
    """Merges several RowNets' slot tracks of the same scans into one tracks folder (IDEAS R10).

    The output holds the same ``<id>.npz`` files as a kernel's ``tracks_<set>``, so ``decode-rows`` reads it
    unchanged; ``merge.json`` beside them names the source folders.
    """
    import json
    import time

    from wct.adapters.row_tracks import load_tracks
    from wct.kernel.run_rows import save_tracks
    from wct.tracing.row_ensemble import merge_scans

    sources = [Path(t) for t in args.tracks]
    if len(sources) < 2:
        raise ConfigurationError("merge-tracks needs at least two tracks folders")
    ids = sorted(p.stem for p in sources[0].glob("*.npz"))
    for src in sources[1:]:
        missing = set(ids) - {p.stem for p in src.glob("*.npz")}
        if missing:
            raise ConfigurationError(f"{src} lacks {len(missing)} scans of {sources[0]}, e.g. {min(missing)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for k, well in enumerate(ids, start=1):
        loaded = [load_tracks(src / f"{well}.npz") for src in sources]
        tiling = loaded[0][0]
        if any((t.scan_width, t.scan_height) != (tiling.scan_width, tiling.scan_height) for t, _ in loaded):
            raise ConfigurationError(f"{well}: the tracks folders were written from scans of different sizes")
        merged = merge_scans([tracks for _, tracks in loaded], max_gap=args.max_gap)
        save_tracks(out / f"{well}.npz", (tiling.scan_width, tiling.scan_height), merged)
        if k % 200 == 0:
            print(f"  merged {k} / {len(ids)}", flush=True)
    seconds = time.time() - start
    record = {
        "sources": [str(s) for s in sources],
        "max_gap": args.max_gap,
        "scans": len(ids),
        "seconds": round(seconds, 1),
    }
    (out / "merge.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{out}: {len(ids)} scans merged from {len(sources)} tracks folders in {seconds:.0f} s")
    return 0


def cmd_union_runs(args: argparse.Namespace) -> int:
    """Stores the union of RowNet runs and another run, well by well; scores it unless it is the test set (R4)."""
    layout = DataLayout(DATA)
    store = JsonRunStore(RUNS)
    rownet = store.settings(args.rownet_run)
    if rownet.get("decoder") != "rownet":
        raise ConfigurationError(f"run {args.rownet_run} is not a RowNet decoding")
    extra = [store.settings(run) for run in args.extra_rownet]
    for run, part in zip(args.extra_rownet, extra, strict=True):
        if part.get("decoder") != "rownet":
            raise ConfigurationError(f"run {run} is not a RowNet decoding")
    runs = [args.rownet_run, *args.extra_rownet, args.other_run]
    joined = union_wells(*(store.traced(run) for run in runs))
    settings: dict[str, Any] = {"decoder": "union", "rownet": rownet, "parts": runs}
    if extra:
        settings["rownet_extra"] = extra
    store.open(args.name, settings)
    for well in joined.values():
        store.add_traced(args.name, well)
    per_well = sum(t.n_curves for t in joined.values()) / max(len(joined), 1)
    if set(joined) <= set(layout.test_ids()):
        print(f"{args.name}: {len(joined)} test wells, {per_well:.1f} curves per well (for select-submit)")
        return 0
    rows = CsvAnnotations(layout).solution(sorted(joined))
    scores = _metric(layout, args.jobs).score_per_well(rows, {w: t.curves for w, t in joined.items()})
    store.save_scores(args.name, scores)
    valid = [v for v in scores.values() if v is not None]
    print(
        f"{args.name}: Curve-PQ {sum(valid) / len(valid):.4f} over {len(valid)} wells; {per_well:.1f} curves per well"
    )
    return 0


def cmd_gcp(args: argparse.Namespace) -> int:
    """One step of a RowNet run on a GCP spot VM (CLAUDE.md, section GCP; each run needs the owner's yes and cap)."""
    vm = RowsVm(VmSpec(args.name, args.machine, args.gpus, args.disk, args.hours))
    slug = args.slug
    if args.action == "check":
        vm.gcloud.verify()
        print(f"gcloud runs as the pinned account and project; {args.name}: {vm.state()}")
        print("would create: gcloud " + " ".join(vm.spec.create_args()))
    elif args.action == "create":
        if not args.yes:
            raise ConfigurationError("creating a VM needs the owner's yes and a USD cap; pass --yes once given")
        vm.create()
        print(f"{args.name}: created ({vm.state()}); stops itself after {args.hours} h")
    elif args.action == "push":
        config = PRESETS[args.preset]
        built = build_kernel(REPO, REPO / "build" / "kernels", slug, config, args.allow_dirty)
        token = Path(args.kaggle_token).expanduser() if args.kaggle_token else None
        vm.push(built.folder, REPO / "scripts" / "gcp" / "rows_job.sh", token)
        print(
            f"{args.name}: pushed {built.folder.name} (git {built.git_sha}){'; Kaggle token copied' if token else ''}"
        )
    elif args.action == "start":
        vm.start(slug, args.stop_when_done)
        print(f"{args.name}: job {slug} launched; python -m wct gcp status --name {args.name} --slug {slug}")
    elif args.action == "status":
        print(vm.status(slug))
    elif args.action == "fetch":
        got = vm.fetch(slug, RUNS / "kernels" / slug)
        print("\n".join(str(p) for p in got) or "nothing fetched")
    elif args.action == "delete":
        vm.delete()
        print(f"{args.name}: deleted")
    return 0


def cmd_build_kernel(args: argparse.Namespace) -> int:
    """Builds a Kaggle kernel folder under ``build/kernels/<slug>`` (pushing it is a separate, approved step)."""
    try:
        config = PRESETS[args.preset]
    except KeyError:
        raise ConfigurationError(f"unknown preset {args.preset!r}; known: {', '.join(PRESETS)}") from None
    built = build_kernel(REPO, REPO / "build" / "kernels", args.slug or f"wct-{args.preset}", config, args.allow_dirty)
    print(f"{built.folder}: git {built.git_sha}, sources sha256 {built.sources_sha256}")
    print(f"push (owner's go first): kaggle kernels push -p {built.folder}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command-line grammar."""
    parser = argparse.ArgumentParser(prog="wct", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="data on disk and metric status").set_defaults(fn=cmd_doctor)
    sub.add_parser("build-native-metric", help="compile the metric kernel").set_defaults(fn=cmd_build_native_metric)
    p = sub.add_parser("check-metric", help="annotation scored against itself must give 1.0")
    p.add_argument("--set", default="val60")
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(fn=cmd_check_metric)
    p = sub.add_parser("evaluate", help="trace and score a well set")
    p.add_argument("--tracer", default="baseline", choices=REGISTRY.keys())
    p.add_argument(
        "--source", default="masks", help="probability source: masks (annotation oracle) or probs:<folder of PNG maps>"
    )
    p.add_argument("--set", default="val60")
    p.add_argument("--limit", type=int, default=None, help="only the first N wells of the set")
    p.add_argument("--run", default=None, help="run name (default: tracer__source__set)")
    p.add_argument("--workers", type=int, default=4, help="tracing processes")
    p.add_argument("--jobs", type=int, default=4, help="metric processes")
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("submit-file", help="trace the test wells and write a checked submission zip")
    p.add_argument("--tracer", default="baseline", choices=REGISTRY.keys())
    p.add_argument("--source", required=True, help="probs:<folder of test PNG maps>")
    p.add_argument("--run", default=None, help="run name (default: tracer__source__test)")
    p.add_argument("--workers", type=int, default=4, help="tracing processes")
    p.set_defaults(fn=cmd_submit_file)
    p = sub.add_parser("select-submit", help="keep a traced test run's likely-paired curves and write a zip")
    p.add_argument("--run", required=True, help="traced test run (e.g. <tracer>__<maps>__test)")
    p.add_argument("--model", required=True, help="pickled curve model (runs/models/*.pkl)")
    p.add_argument("--keep", type=float, required=True, help="smallest kept chance of being paired")
    p.add_argument(
        "--keep-mask",
        type=float,
        default=None,
        help="union runs: smallest kept chance of mask curves (--keep then applies to RowNet curves)",
    )
    p.add_argument("--window-model", default="", help="per-window part model (window_classifier.py); empty: off")
    p.add_argument("--window-keep", type=float, default=0.5, help="smallest kept part chance per window")
    p.add_argument("--add-model", default="", help="per-window addition model (window_add.py); empty: off")
    p.add_argument("--add-keep", type=float, default=0.4, help="smallest added part chance per window")
    p.add_argument(
        "--twin-overlap",
        type=float,
        default=1.0,
        help="union runs: drop other-source twins covering this share (1 off)",
    )
    p.add_argument("--source", required=True, help="the run's probability maps, probs:<folder>")
    p.add_argument("--workers", type=int, default=3)
    p.set_defaults(fn=cmd_select_submit)
    p = sub.add_parser("build-kernel", help="build a Kaggle GPU kernel folder")
    p.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    p.add_argument("--slug", default=None, help="kernel slug (default: wct-<preset>)")
    p.add_argument("--allow-dirty", action="store_true", help="local test only: build from uncommitted sources")
    p.set_defaults(fn=cmd_build_kernel)
    p = sub.add_parser("decode-rows", help="decode RowNet kernel tracks: score a well set or write a test zip")
    p.add_argument("--tracks", required=True, help="folder of <id>.npz, e.g. runs/kernels/<slug>/tracks_b12")
    p.add_argument("--set", required=True, help="b12, val60 or test")
    p.add_argument("--presence", type=float, default=0.5)
    p.add_argument("--max-dx", type=float, default=6.0)
    p.add_argument("--min-rows", type=int, default=8, help="drop curves present on fewer output rows")
    p.add_argument("--smooth", type=int, default=0, help="running median of x over this many rows (odd; 0 off)")
    p.add_argument("--max-step", type=float, default=0.0, help="cut a piece where x jumps more than this, px (0 off)")
    p.add_argument("--jobs", type=int, default=3)
    p.set_defaults(fn=cmd_decode_rows)
    p = sub.add_parser("predict-rows", help="write RowNet slot tracks locally (MPS) from a kernel's rownet.pt")
    p.add_argument("--weights", required=True, help="e.g. runs/kernels/wct-rows-v1/rownet.pt")
    p.add_argument(
        "--blend-with", action="append", default=[], metavar="WEIGHTS", help="another rownet.pt of the same size"
    )
    p.add_argument(
        "--blend",
        default="distributions",
        choices=("distributions", "weights"),
        help="average the networks' per-row distributions or their weights",
    )
    p.add_argument("--set", required=True, choices=("b12", "test"))
    p.add_argument("--flip", action="store_true", help="flip test-time augmentation")
    p.add_argument("--device", default=None, help="torch device (default: mps if available, else cpu)")
    p.add_argument("--limit", type=int, default=0, help="only the first N scans (0: all)")
    p.add_argument(
        "--out", default=None, help="tracks folder (default: runs/kernels/<kernel>-<device>[-flip]/tracks_<set>)"
    )
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    p.set_defaults(fn=cmd_predict_rows)
    p = sub.add_parser("merge-tracks", help="merge several RowNets' slot tracks of the same scans (IDEAS R10)")
    p.add_argument("tracks", nargs="+", help="tracks folders, e.g. runs/kernels/<kernel>-mps-flip/tracks_b12")
    p.add_argument("--out", required=True, help="output folder, e.g. runs/kernels/wct-rows-v12-mps-flip/tracks_b12")
    p.add_argument("--max-gap", type=float, default=None, help="keep matched slots further apart than this (bins)")
    p.set_defaults(fn=cmd_merge_tracks)
    p = sub.add_parser("union-runs", help="store a RowNet run's curves plus another run's, well by well")
    p.add_argument("rownet_run", help="run stored by decode-rows")
    p.add_argument("other_run", help="e.g. the mask pipeline's unfiltered run of the same wells")
    p.add_argument(
        "--extra-rownet",
        action="append",
        default=[],
        metavar="RUN",
        help="another decode-rows run of the same wells, joined after rownet_run as its own source (repeatable)",
    )
    p.add_argument("--name", required=True, help="name of the union run (kept short: zip names extend it)")
    p.add_argument("--jobs", type=int, default=3, help="metric processes")
    p.set_defaults(fn=cmd_union_runs)
    p = sub.add_parser("gcp", help="RowNet training on a GCP spot VM (owner's yes and USD cap per run)")
    p.add_argument("action", choices=("check", "create", "push", "start", "status", "fetch", "delete"))
    p.add_argument("--name", default="wct-rows-v2", help="VM name (must start with wct-)")
    p.add_argument("--slug", default="wct-rows-v2-wells", help="kernel slug: output folder and runs/kernels/<slug>")
    p.add_argument("--preset", default="rows_v2_wells_gcp", choices=sorted(PRESETS), help="push: kernel preset")
    p.add_argument("--machine", default="n1-highmem-8")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--disk", type=int, default=250, help="boot disk, GB")
    p.add_argument("--hours", type=int, default=10, help="the VM stops itself after this long")
    p.add_argument("--kaggle-token", default=None, help="push: copy this kaggle.json (deleted after the download)")
    p.add_argument("--stop-when-done", action="store_true", help="start: shut the VM down when the run is done")
    p.add_argument("--allow-dirty", action="store_true", help="push: build from uncommitted sources (tests only)")
    p.add_argument("--yes", action="store_true", help="create: the owner said yes and set a cap")
    p.set_defaults(fn=cmd_gcp)
    p = sub.add_parser("compare", help="paired bootstrap of two scored runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--plain", action="store_true", help="skip the comparison weighted to the test scan kinds")
    p.set_defaults(fn=cmd_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one command; a ``WctError`` becomes a one-line message and exit status 2."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except WctError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
