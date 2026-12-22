"""Screen a per-curve classifier (IDEAS T2) on a stored b12 run: which traced curves to submit.

1. Features: ``wct.tracing.curve_features`` for every curve of every well (map, scan, other curves); labels: in how
   many 1,600-row windows the metric pairs the curve and in how many it leaves it unpaired
   (``spurious.curve_windows``). Both are cached in ``runs/<run>/curve_table.npz`` (local, not in git).
2. Out-of-fold chance of being paired: gradient boosting, 5 folds grouped by well; each curve enters twice, as
   paired with weight = paired windows and as unpaired with weight = unpaired windows.
3. For each threshold, curves under it are dropped and the run is rescored with the official metric. The threshold
   is chosen on the b12 wells outside val60; val60 is reported as held out. The metric's own break-even (keep a
   curve if P * F > S / 2, about 0.4 here) is one of the thresholds.
4. The chosen threshold is compared with a reference run (paired bootstrap over wells).

5. A model trained on all wells of the run is saved to ``runs/models/<run>.pkl`` for ``python -m wct select-submit``.

The run's settings decide its features (``curve_table_from_settings``): a RowNet run (``decode-rows``) also gets the
decoder's features, found by re-decoding its tracks; a union run (``union-runs``, OpenSpec ``row-union``) gets the
decoder features of its RowNet curves (NaN for the others) and the source features.

Usage: .venv/bin/python scripts/analysis/curve_classifier.py <run> <probability folder> <reference run> [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import _load_metric
from sklearn.model_selection import GroupKFold
from spurious import curve_windows

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer, ScanCurveTable
from wct.adapters.curve_tables import curve_table_from_settings
from wct.adapters.images import PngProbabilities, TiffImages
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.application.ports import CurveTable
from wct.domain.curves import encode_curves, parse_curves
from wct.tracing.curve_features import FEATURE_NAMES

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
_STATE: dict[str, Any] = {}


def _table(run: str, folder: str) -> tuple[CurveTable, tuple[str, ...]]:
    """The run's curve feature table and its columns (mask, RowNet or union; ``curve_table_from_settings``)."""
    scan = ScanCurveTable(TiffImages(DataLayout(REPO / "data/raw")), PngProbabilities(Path(folder)))
    return curve_table_from_settings(JsonRunStore(REPO / "runs").settings(run), scan)


def _init(folder: str, run: str) -> None:
    _STATE["metric"] = _load_metric()
    _STATE["table"] = _table(run, folder)[0]


def _well(args: tuple[str, str, str, str]) -> tuple[str, np.ndarray, np.ndarray]:
    """(well, features, [paired windows, unpaired windows]) of one well."""
    well, gt, pred, zone = args
    curves = parse_curves(pred, well)
    x = _STATE["table"].features(well, curves)
    windows = curve_windows(_STATE["metric"], gt, pred, zone)
    y = np.array([windows.get(i, [0, 0]) for i in range(len(curves))], dtype=np.float64).reshape(-1, 2)
    return well, x, y


def table(run: str, folder: Path, procs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, labels and well ids of every curve of the run (cached)."""
    cache = REPO / "runs" / run / "curve_table.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"], z["wells"]
    traced = JsonRunStore(REPO / "runs").traced(run)
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(sorted(traced))
    tasks = [(r.well_id, r.curves, traced[r.well_id].curves, r.zone) for r in rows]
    xs, ys, ws = [], [], []
    with mp.Pool(procs, initializer=_init, initargs=(str(folder), run)) as pool:
        for k, (well, x, y) in enumerate(pool.imap(_well, tasks, chunksize=2)):
            xs.append(x)
            ys.append(y)
            ws.extend([well] * len(x))
            if (k + 1) % 50 == 0:
                print(f"  features {k + 1} / {len(tasks)}", flush=True)
    x, y, wells = np.vstack(xs), np.vstack(ys), np.array(ws)
    np.savez_compressed(cache, x=x, y=y, wells=wells)
    return x, y, wells


def out_of_fold(x: np.ndarray, y: np.ndarray, wells: np.ndarray, names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Out-of-fold chance of each curve being paired (5 folds grouped by well)."""
    p = np.zeros(len(x))
    for train, test in GroupKFold(5).split(x, groups=wells):
        p[test] = BoostedCurveScorer.train(x[train], y[train], names).chance_paired(x[test])
    return p


def main() -> None:
    """Prints rescored b12 / val60 per threshold and the chosen threshold against the reference."""
    run, folder, reference = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    names = _table(run, str(folder))[1]
    x, y, wells = table(run, folder, procs)
    print(f"{run}: {len(x)} curves; paired curve-windows {y[:, 0].sum():.0f}, unpaired {y[:, 1].sum():.0f}")
    p = out_of_fold(x, y, wells, names)
    share = y[:, 0] / np.maximum(y.sum(axis=1), 1)
    scored = y.sum(axis=1) > 0
    print(
        f"  OOF: mean P on mostly paired {p[scored & (share > 0.5)].mean():.3f}, mostly unpaired "
        f"{p[scored & (share <= 0.5)].mean():.3f}"
    )
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    store = JsonRunStore(REPO / "runs")
    traced = store.traced(run)
    ids = sorted(traced)
    rows = annotations.solution(ids)
    curves = {w: parse_curves(traced[w].curves, w) for w in ids}
    probs_by_well: dict[str, np.ndarray] = {w: p[wells == w] for w in ids}
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    results = {}
    for t in THRESHOLDS:
        preds = {w: encode_curves([c for c, q in zip(curves[w], probs_by_well[w], strict=True) if q >= t]) for w in ids}
        scores = metric.score_per_well(rows, preds)
        results[t] = scores
        tune = np.mean([v for w, v in scores.items() if v is not None and w not in held])
        test = np.mean([v for w, v in scores.items() if v is not None and w in held])
        allw = np.mean([v for v in scores.values() if v is not None])
        print(f"  P >= {t:.2f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {test:.4f}", flush=True)
    best = max(THRESHOLDS, key=lambda t: np.mean([v for w, v in results[t].items() if v is not None and w not in held]))
    chosen = results[best]
    name = f"{run}__clf{round(best * 100):03d}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, chosen)
    print(f"saved per-well scores as run {name} (out of fold; compare it with python -m wct compare)")
    ref = store.scores(reference)
    if ref:
        d = np.array([v - r for w, v in chosen.items() if v is not None and (r := ref.get(w)) is not None])
        rng = np.random.default_rng(0)
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(
            f"chosen P >= {best}: b12 - {reference} = {d.mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]; "
            f"better {int((d > 0).sum())}, worse {int((d < 0).sum())}"
        )
    print("features:", ", ".join(names))
    model_path = REPO / "runs/models" / f"{run}.pkl"
    BoostedCurveScorer.train(x, y, names).save(model_path)
    print(f"model trained on all {len(set(wells))} wells: {model_path}")


if __name__ == "__main__":
    main()
