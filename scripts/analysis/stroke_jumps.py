"""What the far offsets of the recall oracle's pairs are (OpenSpec ``stroke-jumps``).

D39 splits the oracle's shape loss; ``offset_far`` (0.0284) is the F lost on points more than ``NEAR`` (8 px) from
the partner curve at a depth both trace. Per pair of every scored window this script asks:

- prediction side: each run of consecutive far points of the predicted curve, by length, and whether the run lies on
  another annotated curve of the window (at least half its points within 4 px of one: the candidate switched strokes)
  or on none (it wanders);
- annotation side: the annotated curve's far points, and the share of them within 4 px of some other candidate of
  the pool (the right stroke is traced, by another candidate: a split and splice can win it back) or of none.

Reads the oracle prediction and pool that ``oracle_budget.py`` caches (``runs/<run>__wr_all_cut/oracle_budget.json``).

Usage: .venv/bin/python scripts/analysis/stroke_jumps.py <union run> [procs]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import TAU, _load_metric
from oracle_budget import _point_kinds, scored_windows
from scipy.spatial import cKDTree

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout

REPO = Path(__file__).resolve().parents[2]
RUN_EDGES = (20, 100, 400)
COLUMNS = (
    "pred_points",
    "pred_far",
    "far_on_other_gt",
    "far_loose",
    *(f"run_lt_{e}" for e in RUN_EDGES),
    f"run_ge_{RUN_EDGES[-1]}",
    "gt_points",
    "gt_far",
    "gt_far_pool_covered",
)
_STATE: dict[str, Any] = {}


def _init() -> None:
    """Worker state: the metric module."""
    _STATE["metric"] = _load_metric()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of every run of ``True`` in ``mask``."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def _near(tree: cKDTree | None, pts: np.ndarray) -> np.ndarray:
    """Which of ``pts`` lie within 4 px of the tree's points."""
    if tree is None or len(pts) == 0:
        return np.zeros(len(pts), bool)
    d, _ = tree.query(pts, distance_upper_bound=TAU + 1e-9)
    return np.asarray(np.isfinite(d), dtype=bool)


def jumps_well(task: tuple[str, str, str, str, str]) -> tuple[str, np.ndarray]:
    """One well's counts (``COLUMNS``) summed over the pairs of its scored windows.

    Args:
        task: Well id, annotated curves, oracle prediction, candidate pool (all encoded) and zone.

    Returns:
        The well id and the counts.
    """
    well, gt_cell, pred_cell, pool_cell, zone_cell = task
    metric = _STATE["metric"]
    pool_curves = metric._parse_curves(pool_cell, ValueError, "pool")
    pool_all = metric._Parts(pool_curves) if pool_curves else None
    out = np.zeros(len(COLUMNS))
    for sw in scored_windows(metric, gt_cell, pred_cell, zone_cell):
        if not sw.pairs:
            continue
        pool = pool_all.window(sw.zone) if pool_all is not None else []
        for r, c, _ in sw.pairs:
            g, p = sw.gs[c], sw.ps[r]
            others = [h.pts for j, h in enumerate(sw.gs) if j != c]
            other_tree = cKDTree(np.concatenate(others)) if others else None
            _, _, far_p = _point_kinds(p, g)
            on_other = _near(other_tree, p.pts)
            out[0] += len(p.pts)
            out[1] += far_p.sum()
            for a, b in _runs(far_p):
                n = b - a
                if on_other[a:b].mean() >= 0.5:
                    out[2] += n
                else:
                    out[3] += n
                out[4 + int(np.searchsorted(RUN_EDGES, n, "right"))] += n
            _, _, far_g = _point_kinds(g, p)
            # The pool's other candidates: those not within 4 px of most of the predicted curve itself.
            p_tree = cKDTree(p.pts)
            rest = [q.pts for q in pool if _near(p_tree, q.pts).mean() < 0.5]
            rest_tree = cKDTree(np.concatenate(rest)) if rest else None
            out[8] += len(g.pts)
            out[9] += far_g.sum()
            out[10] += _near(rest_tree, g.pts[far_g]).sum()
    return well, out


def main() -> None:
    """Prints the far-offset breakdown summed over every pair of the oracle's scored windows."""
    run = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    t0 = time.time()
    cache = json.loads((REPO / "runs" / f"{run}__wr_all_cut" / "oracle_budget.json").read_text())
    oracle, pool = cache["oracle"], cache["pool"]
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(sorted(oracle))
    tasks = [(r.well_id, r.curves, oracle[r.well_id], pool[r.well_id], r.zone) for r in rows]
    with mp.Pool(procs, initializer=_init) as workers:
        total = sum((v for _, v in workers.imap(jumps_well, tasks)), np.zeros(len(COLUMNS)))
    print(f"{run} recall oracle pairs ({time.time() - t0:.0f} s):")
    for name, v in zip(COLUMNS, total, strict=True):
        print(f"  {name:22s} {v:14.0f}")
    pf, gf = total[1], total[9]
    print(f"  far share of predicted points {pf / total[0]:.4f}; on another annotated curve {total[2] / pf:.3f}")
    print(f"  far share of annotated points {gf / total[8]:.4f}; covered by another candidate {total[10] / gf:.3f}")


if __name__ == "__main__":
    main()
