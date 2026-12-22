"""Why annotated curves go unmatched in a scored run: per-window diagnosis with the metric's own geometry.

For every 1,600-row window and every annotated curve that the matching leaves unpaired, the cause is one of:

- ``uncovered``: under half of its points lie within 4 px of any predicted point (pixels missing or curve dropped);
- ``merged``: covered, and the predicted curve covering most of it is paired with another annotated curve;
- ``fragmented``: covered, but by several predicted curves none of which reaches F >= 0.5 on its own;
- ``low_precision``: covered mostly by one unpaired predicted curve whose F stays below 0.5 (it runs elsewhere too).

Usage: .venv/bin/python scripts/analysis/miss_causes.py <run> [max_wells]
"""

from __future__ import annotations

import collections
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]
TAU = 4.0
WINDOW = 1600


def _load_metric() -> Any:
    spec = importlib.util.spec_from_file_location("metric_diag", REPO / "data/raw/metric.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load data/raw/metric.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _f_matrix(gs: list[Any], ps: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """F (rows predicted, columns annotated) and recall matrices, as the metric defines them."""
    f = np.zeros((len(ps), len(gs)))
    rec = np.zeros((len(ps), len(gs)))
    for i, p in enumerate(ps):
        for j, g in enumerate(gs):
            dp, _ = g.tree.query(p.pts, distance_upper_bound=TAU + 1e-9)
            dg, _ = p.tree.query(g.pts, distance_upper_bound=TAU + 1e-9)
            pr, rc = float(np.isfinite(dp).mean()), float(np.isfinite(dg).mean())
            rec[i, j] = rc
            f[i, j] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    return f, rec


def diagnose_well(metric: Any, gt_cell: str, pred_cell: str, zone_cell: str) -> collections.Counter[str]:
    """Counts of matched curves and of each miss cause over the well's windows."""
    counts: collections.Counter[str] = collections.Counter()
    zone = metric._parse_zone(zone_cell)
    g_all = metric._Parts(metric._parse_curves(gt_cell, ValueError, "gt"))
    pred = metric._parse_curves(pred_cell, ValueError, "pred")
    p_all = metric._Parts(pred) if pred else None
    for ya in np.arange(math.floor(zone[:, 1].min() / WINDOW) * WINDOW, zone[:, 3].max(), WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        gs = g_all.window(zc)
        if not gs:
            continue
        counts["windows"] += 1
        ps = p_all.window(zc) if p_all is not None else []
        counts["predicted"] += len(ps)
        if not ps:
            counts["uncovered"] += len(gs)
            continue
        f, rec = _f_matrix(gs, ps)
        rows, cols = linear_sum_assignment(-f)
        paired = {int(c): int(r) for r, c in zip(rows, cols, strict=True) if f[r, c] >= 0.5}
        counts["matched"] += len(paired)
        counts["spurious"] += len(ps) - len(paired)
        tree = cKDTree(np.concatenate([p.pts for p in ps]))
        for j, g in enumerate(gs):
            if j in paired:
                continue
            d, _ = tree.query(g.pts, distance_upper_bound=TAU + 1e-9)
            if np.isfinite(d).mean() < 0.5:
                counts["uncovered"] += 1
                continue
            best = int(np.argmax(rec[:, j]))
            if best in paired.values():
                counts["merged"] += 1
            elif rec[best, j] < 0.5:
                counts["fragmented"] += 1
            else:
                counts["low_precision"] += 1
    return counts


def main() -> None:
    """Prints the cause counts per window for a run."""
    run = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    traced = JsonRunStore(REPO / "runs").traced(run)
    ids = sorted(traced)[:limit]
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(ids)
    metric = _load_metric()
    total: collections.Counter[str] = collections.Counter()
    for row in rows:
        total += diagnose_well(metric, row.curves, traced[row.well_id].curves, row.zone)
    w = total["windows"]
    print(f"{run}: {len(rows)} wells, {w} windows; per window:")
    for key in ("matched", "uncovered", "merged", "fragmented", "low_precision", "spurious", "predicted"):
        print(f"  {key:14s} {total[key] / w:.2f}")


if __name__ == "__main__":
    main()
