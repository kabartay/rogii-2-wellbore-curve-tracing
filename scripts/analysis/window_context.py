"""Context screen of D34's per-window cut (IDEAS K2c, OpenSpec ``window-context``).

1. D33's kept curves and D34's cached part table (``window_classifier.py``: features, labels, curve and window per
   part). Context features per part (``wct.tracing.window_features``): evidence along the part (mask-network
   probability, RowNet presence) and the density of union candidates in its window. Cached in
   ``runs/<run>/window_context_r<tr>_m<tm>.npz``.
2. Variants, each out of fold by well (GroupKFold(5), the folds of ``window_classifier.py``):
   ``d34`` (D34's features), ``ctx`` (+ evidence and density), ``d34_stack`` and ``ctx_stack`` (+ the first stage's
   chances of the same curve's other parts). Stacking is nested: per outer fold the second stage trains on
   first-stage chances that are out of fold within the training wells and is applied to chances of a first stage
   trained on all training wells, so no stage has seen the test fold.
3. Per variant and threshold every kept curve is cut (``cut_curves``) and the run rescored; the threshold is chosen
   outside val60 and the variant's scores are stored as ``<run>__wcx_<variant>_t<threshold>`` for
   ``python -m wct compare``.
4. With ``--save <variant>``: the variant's models trained on every scored part are written to ``runs/models``.

Usage: .venv/bin/python scripts/analysis/window_context.py <union run> <probability folder> <tr> <tm> <o> [procs]
       [--save <variant>]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from miss_causes import WINDOW
from oracle_select import PipelineSelection, pipeline_selection
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from source_thresholds import source_keep

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.images import PngProbabilities
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.adapters.row_tracks import RowSources, row_sources_from_settings
from wct.domain.curves import Curve, encode_curves
from wct.domain.types import FloatArray
from wct.tracing.window_features import (
    DENSITY_FEATURE_NAMES,
    EVIDENCE_FEATURE_NAMES,
    STACK_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    WindowParts,
    cut_curves,
    density_features,
    evidence_features,
    stack_features,
    window_parts,
)

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.3, 0.4, 0.45, 0.5, 0.55, 0.6)
FOLDS = 5
VARIANTS = ("d34", "ctx", "d34_stack", "ctx_stack")

_rows: RowSources | None = None
_probs: PngProbabilities | None = None


def _init(settings: dict[str, object], folder: str) -> None:
    """Worker state: the run's RowNet decoding and the mask network's maps."""
    global _rows, _probs
    _rows = row_sources_from_settings(settings)
    _probs = PngProbabilities(Path(folder))


def _context(
    task: tuple[str, list[Curve], FloatArray, list[Curve], FloatArray, list[int], np.ndarray, np.ndarray],
) -> tuple[str, FloatArray]:
    """Evidence and density features of one well's parts, in the cached table's order."""
    well, kept, kept_chance, candidates, chances, kept_index, curve, window = task
    assert _rows is not None
    assert _probs is not None
    parts = window_parts(kept, kept_chance, WINDOW)
    if not (np.array_equal(parts.curve, curve) and np.array_equal(parts.window, window)):
        raise RuntimeError(f"{well}: parts differ from the cached window table")
    ev = evidence_features(kept, parts, WINDOW, _probs.probability(well), _rows.presence_rows(well, kept))
    de = density_features(kept, parts, WINDOW, candidates, chances, kept_index)
    return well, np.hstack([ev, de])


def stacked(wells: np.ndarray, curve: np.ndarray, window: np.ndarray, q: FloatArray) -> FloatArray:
    """``stack_features`` of every part, well by well (parts of a well are contiguous)."""
    out = np.zeros((len(q), len(STACK_FEATURE_NAMES)))
    for w in np.unique(wells):
        on = wells == w
        out[on] = stack_features(WindowParts(curve[on], window[on], np.zeros((int(on.sum()), 0))), q[on])
    return out


def out_of_fold(x: FloatArray, windows: FloatArray, wells: np.ndarray, names: tuple[str, ...]) -> FloatArray:
    """Out-of-fold chance per part, GroupKFold by well."""
    q = np.zeros(len(x))
    for train, test in GroupKFold(FOLDS).split(x, groups=wells):
        q[test] = BoostedCurveScorer.train(x[train], windows[train], names).chance_paired(x[test])
    return q


def nested_stack(
    x: FloatArray, windows: FloatArray, wells: np.ndarray, curve: np.ndarray, window: np.ndarray, names: tuple[str, ...]
) -> FloatArray:
    """Out-of-fold second-stage chance per part; neither stage sees the outer test fold."""
    names2 = names + STACK_FEATURE_NAMES
    q = np.zeros(len(x))
    for train, test in GroupKFold(FOLDS).split(x, groups=wells):
        inner = out_of_fold(x[train], windows[train], wells[train], names)
        s_train = stacked(wells[train], curve[train], window[train], inner)
        first = BoostedCurveScorer.train(x[train], windows[train], names).chance_paired(x[test])
        s_test = stacked(wells[test], curve[test], window[test], first)
        second = BoostedCurveScorer.train(np.hstack([x[train], s_train]), windows[train], names2)
        q[test] = second.chance_paired(np.hstack([x[test], s_test]))
    return q


def _kept(sel: PipelineSelection, tr: float, tm: float, o: float) -> dict[str, list[int]]:
    """D33's kept indices per well."""
    col = sel.names.index("src_rownet")
    out = {}
    for w in sel.ids:
        on = sel.wells == w
        out[w] = source_keep(sel.chance[on], sel.x[on, col] > 0.5, sel.cover[w], tr, tm, o)
    return out


def main() -> None:
    """Prints AUC and b12 / tune / val60 per variant and threshold; stores each variant's chosen scores."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else ""
    if save:
        args.remove(save)
    run, folder = args[0], args[1]
    tr, tm, o = float(args[2]), float(args[3]), float(args[4])
    procs = int(args[5]) if len(args) > 5 else 3
    tag = f"r{round(tr * 100):03d}_m{round(tm * 100):03d}"
    t0 = time.time()
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    kept_idx = _kept(sel, tr, tm, o)
    kept = {w: [sel.curves[w][i] for i in kept_idx[w]] for w in sel.ids}
    print(f"selection: {time.time() - t0:.0f} s", flush=True)
    z = np.load(REPO / "runs" / run / f"window_table_{tag}.npz")
    x, y, wells, curve, window = z["x"], z["y"], z["wells"], z["curve"], z["window"]
    cache = REPO / "runs" / run / f"window_context_{tag}.npz"
    if cache.exists():
        ctx = np.load(cache)["ctx"]
    else:
        store = JsonRunStore(REPO / "runs")
        tasks = []
        for w in sel.ids:
            on = np.flatnonzero(sel.wells == w)
            pw = wells == w
            tasks.append(
                (
                    w,
                    kept[w],
                    sel.chance[on][kept_idx[w]],
                    sel.curves[w],
                    sel.chance[on],
                    kept_idx[w],
                    curve[pw],
                    window[pw],
                )
            )
        with mp.Pool(procs, initializer=_init, initargs=(store.settings(run), folder)) as pool:
            got = dict(pool.imap(_context, tasks, chunksize=2))
        ctx = np.vstack([got[w] for w in sel.ids])
        np.savez_compressed(cache, ctx=ctx)
    print(f"context features: {time.time() - t0:.0f} s", flush=True)
    scored = y >= 0
    windows = np.column_stack([y == 1, y == 0]).astype(np.float64)
    base = tuple(sel.names) + WINDOW_FEATURE_NAMES
    full = base + EVIDENCE_FEATURE_NAMES + DENSITY_FEATURE_NAMES
    xc = np.hstack([x, ctx])
    for k, n in enumerate(EVIDENCE_FEATURE_NAMES + DENSITY_FEATURE_NAMES):
        v = ctx[scored, k]
        ok = np.isfinite(v)
        print(f"  {n}: AUC alone {roc_auc_score(y[scored][ok], v[ok]):.3f} on {int(ok.sum())} parts", flush=True)
    q = {
        "d34": out_of_fold(x, windows, wells, base),
        "ctx": out_of_fold(xc, windows, wells, full),
        "d34_stack": nested_stack(x, windows, wells, curve, window, base),
        "ctx_stack": nested_stack(xc, windows, wells, curve, window, full),
    }
    print(f"classifiers: {time.time() - t0:.0f} s", flush=True)
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    store = JsonRunStore(REPO / "runs")
    feats = x[:, -len(WINDOW_FEATURE_NAMES) :]
    for v in VARIANTS:
        print(f"{v}: AUC on scored parts {roc_auc_score(y[scored], q[v][scored]):.4f}", flush=True)
        best: tuple[float, float, dict[str, float | None]] | None = None
        for t in THRESHOLDS:
            preds = {}
            for w in sel.ids:
                on = wells == w
                parts = WindowParts(curve[on], window[on], feats[on])
                preds[w] = encode_curves(cut_curves(kept[w], parts, q[v][on], t, WINDOW))
            scores = metric.score_per_well(rows, preds)
            tune = float(np.mean([s for w, s in scores.items() if s is not None and w not in held]))
            val = float(np.mean([s for w, s in scores.items() if s is not None and w in held]))
            allw = float(np.mean([s for s in scores.values() if s is not None]))
            print(f"  cut below {t:.2f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
            if best is None or tune > best[0]:
                best = (tune, t, scores)
        assert best is not None
        _, t, scores = best
        name = f"{run}__wcx_{v}_t{round(t * 100):03d}"
        (REPO / "runs" / name).mkdir(exist_ok=True)
        store.save_scores(name, scores)
        print(f"  chosen {t}: stored as run {name} ({time.time() - t0:.0f} s)", flush=True)
    if save:
        xs, names = (xc, full) if save.startswith("ctx") else (x, base)
        stem = REPO / "runs/models" / f"{run}__window_{save}_{tag}"
        BoostedCurveScorer.train(xs, windows, names).save(Path(f"{stem}.pkl"))
        if save.endswith("_stack"):
            s = stacked(wells, curve, window, out_of_fold(xs, windows, wells, names))
            second = BoostedCurveScorer.train(np.hstack([xs, s]), windows, names + STACK_FEATURE_NAMES)
            second.save(Path(f"{stem}__stage2.pkl"))
        print(f"models saved: {stem}*.pkl")


if __name__ == "__main__":
    main()
