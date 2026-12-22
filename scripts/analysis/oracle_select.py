"""Oracle selection on a union run (OpenSpec ``oracle-selection``): how much the selection stage leaves on the table.

The labels are ``curve_classifier.py``'s cached curve table (``runs/<run>/curve_table.npz``): per curve, the
1,600-row windows in which the metric pairs it and those in which it leaves it unpaired, with every curve of the run
present. Each selection below is rescored with the official metric and stored as ``<run>__or_<name>`` for
``python -m wct compare``:

- ``pipe``: the pipeline's own selection (out-of-fold chances, twin suppression at ``t`` / ``o``); reproduces the
  stored ``<run>__nms_...`` scores.
- ``fixdrop``: ``pipe`` plus every curve the metric pairs in at least one window (the classifier's wrong drops undone).
- ``fixkeep``: ``pipe`` minus every curve the metric never pairs (its wrong keeps undone).
- ``any``: only the curves paired in at least one window.
- ``major``: only the curves paired in more windows than they are left unpaired.

The labels come from the full candidate set, so removing a curve can let a twin pair in its place; the oracles are a
guide to the headroom, not an exact bound.

Usage: .venv/bin/python scripts/analysis/oracle_select.py <union run> <probability folder> <t> <o> [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from curve_classifier import _table, out_of_fold
from union_screen import _cover, _init

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.application.selection import suppress_twins
from wct.domain.curves import Curve, encode_curves, parse_curves

REPO = Path(__file__).resolve().parents[2]


def selections(kept: np.ndarray, paired: np.ndarray, unpaired: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean keep masks of one well's curves for every selection the script scores.

    Args:
        kept: The pipeline's keep mask.
        paired: Windows in which the metric pairs each curve.
        unpaired: Windows in which it leaves each curve unpaired.

    Returns:
        Masks by selection name (``pipe``, ``fixdrop``, ``fixkeep``, ``any``, ``major``).
    """
    return {
        "pipe": kept,
        "fixdrop": kept | (paired > 0),
        "fixkeep": kept & (paired > 0),
        "any": paired > 0,
        "major": paired > unpaired,
    }


@dataclass(frozen=True)
class PipelineSelection:
    """A union run's candidates, labels and the pipeline's own selection of them.

    Attributes:
        ids: The run's wells, sorted.
        curves: Parsed curves per well.
        x: Feature table, one row per curve (wells in ``ids`` order within the cached table's order).
        names: Feature column names.
        y: Per curve, paired and unpaired windows.
        wells: Well id per table row.
        chance: Out-of-fold chance of being paired per table row.
        cover: Per well, the ``(n, n)`` twin cover between its curves.
        kept: Per well, the pipeline's keep mask.
    """

    ids: list[str]
    curves: dict[str, list[Curve]]
    x: np.ndarray
    names: tuple[str, ...]
    y: np.ndarray
    wells: np.ndarray
    chance: np.ndarray
    cover: dict[str, np.ndarray]
    kept: dict[str, np.ndarray]


def pipeline_selection(run: str, folder: str, t: float, o: float, procs: int) -> PipelineSelection:
    """The pipeline's selection of a union run's curves: out-of-fold chances, then twin suppression at ``t`` / ``o``.

    Args:
        run: Union run with a cached curve table (``curve_classifier.py``).
        folder: Probability folder of the run's mask source.
        t: Smallest kept chance.
        o: Twin overlap.
        procs: Worker processes for the twin cover.

    Returns:
        Candidates, labels, chances, cover and keep masks.
    """
    store = JsonRunStore(REPO / "runs")
    z = np.load(REPO / "runs" / run / "curve_table.npz")
    x, y, wells = z["x"], z["y"], z["wells"]
    names = _table(run, folder)[1]
    p = out_of_fold(x, y, wells, names)
    traced = store.traced(run)
    ids = sorted(traced)
    with mp.Pool(procs, initializer=_init, initargs=(store.settings(run),)) as pool:
        cover = dict(pool.imap(_cover, [(w, traced[w].curves) for w in ids], chunksize=4))
    kept: dict[str, np.ndarray] = {}
    for w in ids:
        on = wells == w
        mask = np.zeros(int(on.sum()), bool)
        mask[suppress_twins(p[on], cover[w], t, o)] = True
        kept[w] = mask
    curves = {w: parse_curves(traced[w].curves, w) for w in ids}
    return PipelineSelection(ids, curves, x, names, y, wells, p, cover, kept)


def main() -> None:
    """Prints b12 / tune / val60 per selection and the pipeline's error counts; stores per-well scores."""
    run, folder, t, o = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    store = JsonRunStore(REPO / "runs")
    sel = pipeline_selection(run, folder, t, o, procs)
    ids, curves, y, wells = sel.ids, sel.curves, sel.y, sel.wells
    masks = {w: selections(sel.kept[w], y[wells == w, 0], y[wells == w, 1]) for w in ids}
    pipe = np.concatenate([masks[w]["pipe"] for w in ids])
    order = np.concatenate([np.flatnonzero(wells == w) for w in ids])
    py, uy = y[order, 0], y[order, 1]
    print(
        f"{run}: {len(pipe)} curves, {int((py > 0).sum())} paired somewhere; pipeline keeps {int(pipe.sum())}: "
        f"wrong keeps (never paired) {int((pipe & (py == 0)).sum())} ({uy[pipe & (py == 0)].sum():.0f} unpaired "
        f"windows), wrong drops (paired somewhere) {int((~pipe & (py > 0)).sum())} ({py[~pipe & (py > 0)].sum():.0f} "
        f"paired windows)",
        flush=True,
    )
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    for name in ("pipe", "fixdrop", "fixkeep", "any", "major"):
        preds = {w: encode_curves([c for c, k in zip(curves[w], masks[w][name], strict=True) if k]) for w in ids}
        scores = metric.score_per_well(rows, preds)
        tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
        val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
        allw = float(np.mean([v for v in scores.values() if v is not None]))
        stored = f"{run}__or_{name}"
        (REPO / "runs" / stored).mkdir(exist_ok=True)
        store.save_scores(stored, scores)
        print(f"  {name:8s} b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  (run {stored})", flush=True)


if __name__ == "__main__":
    main()
