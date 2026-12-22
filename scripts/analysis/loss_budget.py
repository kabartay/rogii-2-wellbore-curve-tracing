"""Where a scored run loses Curve-PQ, and what a perfect filter of spurious curves could gain.

Per 1,600-row window the metric scores S = sum F / (pairs + 0.5 * missed + 0.5 * spurious). This script recomputes
every window of a run with the metric's own matching and reports, averaged over wells as the metric does:

- the run's score (a check against ``scores.json``);
- the score if every unpaired predicted curve of a window were removed (an exact upper bound on any filter that
  drops whole curves or curve pieces per window: removing a curve never creates a pair);
- the score if, in addition, every missed annotated curve were found with the mean F of the window's pairs;
- mean pairs, missed and spurious curves per window, and the mean F of a pair.

Usage: .venv/bin/python scripts/analysis/loss_budget.py <run> [max_wells (0: all)] [processes]
"""

from __future__ import annotations

import math
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import WINDOW, _load_metric

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]
_METRIC: Any = None


def _windows(gt_cell: str, pred_cell: str, zone_cell: str) -> list[tuple[float, int, int, int]]:
    """(score, pairs, missed, spurious) of every scored window of one well, with the metric's own code."""
    m = _METRIC
    zone = m._parse_zone(zone_cell)
    g_all = m._Parts(m._parse_curves(gt_cell, ValueError, "gt"))
    p_all = m._Parts(m._parse_curves(pred_cell, ValueError, "pred"))
    out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / WINDOW) * WINDOW, zone[:, 3].max(), WINDOW):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], ya)
        zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        g = g_all.window(zc)
        if not g:
            continue
        s, pairs, missed, spurious = m._match(g, p_all.window(zc))
        out.append((float(s), int(pairs), int(missed), int(spurious)))
    return out


def _init() -> None:
    global _METRIC
    _METRIC = _load_metric()


def _well(args: tuple[str, str, str]) -> list[tuple[float, int, int, int]]:
    return _windows(*args)


def main() -> None:
    """Prints the loss budget of one run."""
    run = sys.argv[1]
    limit = (int(sys.argv[2]) or None) if len(sys.argv) > 2 else None
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    traced = JsonRunStore(REPO / "runs").traced(run)
    ids = sorted(traced)[:limit]
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(ids)
    tasks = [(r.curves, traced[r.well_id].curves, r.zone) for r in rows]
    with mp.Pool(procs, initializer=_init) as pool:
        wells = pool.map(_well, tasks, chunksize=4)
    score, no_spur, no_loss, per_window = [], [], [], []
    for windows in wells:
        if not windows:
            continue
        w = np.array(windows, dtype=np.float64)
        s, p, mi, sp = w.T
        sum_f = s * (p + 0.5 * mi + 0.5 * sp)
        mean_f = np.where(p > 0, sum_f / np.maximum(p, 1), 0.0)
        score.append(s.mean())
        no_spur.append(np.where(p > 0, sum_f / np.maximum(p + 0.5 * mi, 1e-9), 0.0).mean())
        no_loss.append(np.where(p > 0, mean_f, 0.0).mean())
        per_window.append(np.column_stack([p, mi, sp, mean_f]))
    pw = np.concatenate(per_window)
    print(f"{run}: {len(score)} wells, {len(pw)} windows")
    print(f"  score                               {np.mean(score):.4f}")
    print(f"  no spurious (perfect filter)        {np.mean(no_spur):.4f}")
    print(f"  no spurious, no missed (F as is)    {np.mean(no_loss):.4f}")
    print(f"  per window: pairs {pw[:, 0].mean():.2f}  missed {pw[:, 1].mean():.2f}  spurious {pw[:, 2].mean():.2f}")
    print(f"  mean F of a pair {pw[pw[:, 0] > 0, 3].mean():.4f}")


if __name__ == "__main__":
    main()
