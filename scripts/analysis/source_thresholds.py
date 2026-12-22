"""Separate chance thresholds for RowNet and mask curves on a union run (IDEAS K2a, OpenSpec ``source-thresholds``).

The out-of-fold chances and the twin cover are ``oracle_select.pipeline_selection``'s. A curve is a candidate when its
chance reaches its own source's threshold; candidates then go through ``suppress_twins`` at overlap ``o`` in falling
chance, as in the pipeline. With both thresholds equal this is the pipeline's selection. Every grid point is rescored
with the official metric (a well whose kept set was scored before reuses its score); the pair is chosen on the b12
wells outside val60 and stored as ``<run>__src_r<tr>_m<tm>`` for ``python -m wct compare``.

Usage: .venv/bin/python scripts/analysis/source_thresholds.py <union run> <probability folder> <o> [procs] [rownet
thresholds] [mask thresholds]  (comma-separated; defaults ``ROWNET`` and ``MASK``)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from oracle_select import pipeline_selection

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.application.selection import suppress_twins
from wct.domain.curves import encode_curves

REPO = Path(__file__).resolve().parents[2]
ROWNET = (0.10, 0.15, 0.20, 0.25, 0.30)
MASK = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)


def source_keep(chance: np.ndarray, rownet: np.ndarray, cover: np.ndarray, tr: float, tm: float, o: float) -> list[int]:
    """Kept indices of one well's curves under per-source thresholds, then twin suppression.

    Args:
        chance: Chance of being paired per curve.
        rownet: True for RowNet curves, False for mask curves.
        cover: ``(n, n)`` twin cover.
        tr: Smallest kept chance of a RowNet curve.
        tm: Smallest kept chance of a mask curve.
        o: Twin overlap.

    Returns:
        Kept indices, ascending.
    """
    return suppress_twins(chance, cover, np.where(rownet, tr, tm), o)


def main() -> None:
    """Prints b12 / tune / val60 for every threshold pair and stores the chosen pair's per-well scores."""
    run, folder, o = sys.argv[1], sys.argv[2], float(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    grid_r = tuple(float(v) for v in sys.argv[5].split(",")) if len(sys.argv) > 5 else ROWNET
    grid_m = tuple(float(v) for v in sys.argv[6].split(",")) if len(sys.argv) > 6 else MASK
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    col = sel.names.index("src_rownet")
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = {r.well_id: r for r in annotations.solution(sel.ids)}
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    cache: dict[tuple[str, tuple[int, ...]], float | None] = {}
    best: tuple[float, float, float, dict[str, float | None]] | None = None
    for tr in grid_r:
        for tm in grid_m:
            kept: dict[str, tuple[int, ...]] = {}
            for w in sel.ids:
                on = sel.wells == w
                rownet = sel.x[on, col] > 0.5
                kept[w] = tuple(source_keep(sel.chance[on], rownet, sel.cover[w], tr, tm, o))
            todo = [w for w in sel.ids if (w, kept[w]) not in cache]
            if todo:
                preds = {w: encode_curves([sel.curves[w][i] for i in kept[w]]) for w in todo}
                new = metric.score_per_well([rows[w] for w in todo], preds)
                cache.update({(w, kept[w]): new[w] for w in todo})
            scores = {w: cache[(w, kept[w])] for w in sel.ids}
            tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
            val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
            allw = float(np.mean([v for v in scores.values() if v is not None]))
            print(
                f"  rownet {tr:.2f} mask {tm:.2f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  "
                f"(rescored {len(todo)} wells)",
                flush=True,
            )
            if best is None or tune > best[0]:
                best = (tune, tr, tm, scores)
    assert best is not None
    _, tr, tm, scores = best
    name = f"{run}__src_r{round(tr * 100):03d}_m{round(tm * 100):03d}"
    store = JsonRunStore(REPO / "runs")
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen rownet {tr} mask {tm}: stored as run {name}")


if __name__ == "__main__":
    main()
