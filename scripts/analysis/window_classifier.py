"""Per-window classifier on D33's selection (IDEAS K2b, OpenSpec ``window-selection`` 2.1).

1. D33's kept curves (``source_thresholds.source_keep``) and, for every part of a kept curve in a 1,600-row window,
   the metric's pairing of it with all kept curves present (``spurious.curve_window_labels``); windows without an
   annotated curve are not scored and carry no label. Cached in ``runs/<run>/window_table_r<tr>_m<tm>.npz``.
2. Features: the curve's own (curve table) plus ``wct.tracing.window_features`` (the part's extent and place, the
   window's crowding, the curve's chance). Out-of-fold chance of the part being paired: histogram gradient boosting
   (``BoostedCurveScorer.train``, as ``select-submit`` loads it), 5 folds grouped by well; unscored parts get a chance
   too (cutting them is free).
3. For each threshold every kept curve is cut down to its windows at or above it (``Curve.within_windows``) and the
   run is rescored with the official metric; the threshold is chosen outside val60 and stored as
   ``<run>__wc_t<threshold>`` for ``python -m wct compare``. The cut is ``wct.tracing.window_features.cut_curves``,
   the code ``select-submit --window-model`` runs.
4. A model trained on every scored part is saved to ``runs/models/<run>__window_r<tr>_m<tm>.pkl``.

Usage: .venv/bin/python scripts/analysis/window_classifier.py <union run> <probability folder> <tr> <tm> <o> [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from miss_causes import WINDOW
from oracle_select import pipeline_selection
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from source_thresholds import source_keep
from window_oracle import _init, _labels

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.domain.curves import encode_curves
from wct.tracing.window_features import WINDOW_FEATURE_NAMES, WindowParts, cut_curves, window_parts

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def main() -> None:
    """Prints the classifier's AUC and b12 / tune / val60 per threshold; stores the chosen threshold's scores."""
    run, folder = sys.argv[1], sys.argv[2]
    tr, tm, o = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    col = sel.names.index("src_rownet")
    kept_idx: dict[str, list[int]] = {}
    for w in sel.ids:
        on = sel.wells == w
        kept_idx[w] = source_keep(sel.chance[on], sel.x[on, col] > 0.5, sel.cover[w], tr, tm, o)
    kept = {w: [sel.curves[w][i] for i in kept_idx[w]] for w in sel.ids}
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    cache = REPO / "runs" / run / f"window_table_r{round(tr * 100):03d}_m{round(tm * 100):03d}.npz"
    if cache.exists():
        z = np.load(cache)
        x, y, wells, curve, window = z["x"], z["y"], z["wells"], z["curve"], z["window"]
    else:
        tasks = [(r.well_id, r.curves, encode_curves(kept[r.well_id]), r.zone) for r in rows]
        with mp.Pool(procs, initializer=_init) as pool:
            labels = dict(pool.imap(_labels, tasks, chunksize=2))
        xs, ys, ws, cs, ks = [], [], [], [], []
        for w in sel.ids:
            on = np.flatnonzero(sel.wells == w)[kept_idx[w]]
            parts = window_parts(kept[w], sel.chance[on], WINDOW)
            lab = {(i, k): p for i, wins in labels[w].items() for k, p in wins}
            xs.append(np.hstack([sel.x[on][parts.curve], parts.features]))
            ys.append(
                [float(lab[(i, k)]) if (i, k) in lab else -1.0 for i, k in zip(parts.curve, parts.window, strict=True)]
            )
            ws.extend([w] * len(parts.curve))
            cs.append(parts.curve)
            ks.append(parts.window)
        x, y, wells = np.vstack(xs), np.concatenate(ys), np.array(ws)
        curve, window = np.concatenate(cs), np.concatenate(ks)
        np.savez_compressed(cache, x=x, y=y, wells=wells, curve=curve, window=window)
    scored = y >= 0
    print(
        f"{run} at rownet {tr} mask {tm}: {len(y)} curve-window parts, {int(scored.sum())} scored, "
        f"paired {int((y == 1).sum())}, unpaired {int((y == 0).sum())}",
        flush=True,
    )
    names = sel.names + WINDOW_FEATURE_NAMES
    windows = np.column_stack([y == 1, y == 0]).astype(np.float64)  # one paired or unpaired window per scored part
    q = np.zeros(len(y))
    for train, test in GroupKFold(5).split(x, groups=wells):
        q[test] = BoostedCurveScorer.train(x[train], windows[train], names).chance_paired(x[test])
    chance_col = x.shape[1] - 1  # win_chance, the last window feature
    print(
        f"  AUC of paired on scored parts: window model {roc_auc_score(y[scored], q[scored]):.3f}, "
        f"curve chance alone {roc_auc_score(y[scored], x[scored, chance_col]):.3f}",
        flush=True,
    )
    store = JsonRunStore(REPO / "runs")
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    best: tuple[float, float, dict[str, float | None]] | None = None
    for t in THRESHOLDS:
        preds = {}
        for w in sel.ids:
            on = wells == w
            parts = WindowParts(curve[on], window[on], x[on, -len(WINDOW_FEATURE_NAMES) :])
            preds[w] = encode_curves(cut_curves(kept[w], parts, q[on], t, WINDOW))
        scores = metric.score_per_well(rows, preds)
        tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
        val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
        allw = float(np.mean([v for v in scores.values() if v is not None]))
        print(f"  cut below {t:.2f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
        if best is None or tune > best[0]:
            best = (tune, t, scores)
    assert best is not None
    _, t, scores = best
    name = f"{run}__wc_t{round(t * 100):03d}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen {t}: stored as run {name}")
    model_path = REPO / "runs/models" / f"{run}__window_r{round(tr * 100):03d}_m{round(tm * 100):03d}.pkl"
    BoostedCurveScorer.train(x, windows, names).save(model_path)
    print(f"window model trained on all {len(set(wells.tolist()))} wells: {model_path}")


if __name__ == "__main__":
    main()
