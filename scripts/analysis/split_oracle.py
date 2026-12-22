"""Recall oracle of the candidate pool split at shared stretches (IDEAS K9, OpenSpec ``split-oracle``).

D41 and D43: candidates merged across annotated curves cost about 0.045 at the recall oracle. Every candidate of the
cached pool (``oracle_budget.py``) is split where a stretch it shares with another candidate begins or ends
(``split_at_shared``); the pieces join the pool. The recall oracle is then rebuilt as D37 builds it: every candidate
labelled per scored window with all candidates present, cut to its paired windows, and scored by the metric. Its
rise over D37's 0.8863 is the ceiling of a pipeline retrained on the split pool.

Labelling parses pools above the metric's per-well limits (300 curves, 5 M points); the workers lift those limits
for labelling only. The oracle prediction itself is scored by the unmodified metric.

Usage: .venv/bin/python scripts/analysis/split_oracle.py <union run> <tol> <min_run> <min_len> [procs]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import _load_metric
from spurious import curve_window_labels
from window_oracle import cut_to_paired

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.domain.curves import encode_curves, parse_curves
from wct.tracing.shared_cut import split_at_shared

REPO = Path(__file__).resolve().parents[2]
_STATE: dict[str, Any] = {}


def _init() -> None:
    """Worker state: the metric module with its per-well limits lifted (labelling only)."""
    metric = _load_metric()
    metric.MAX_CURVES = 10**9
    metric.MAX_POINTS = 10**12
    _STATE["metric"] = metric


def _oracle_well(task: tuple[str, str, str, str, float, float, float]) -> tuple[str, str, int, int]:
    """One well: the split pool's oracle prediction (encoded), the pool size and the number of pieces added."""
    well, gt, pool_cell, zone, tol, min_run, min_len = task
    curves = parse_curves(pool_cell, well)
    pool = curves + split_at_shared(curves, tol, min_run, min_len)
    labels = curve_window_labels(_STATE["metric"], gt, encode_curves(pool), zone)
    return well, encode_curves(cut_to_paired(pool, labels)), len(pool), len(pool) - len(curves)


def main() -> None:
    """Prints the split pool's size and its recall oracle against D37's; stores the per-well scores."""
    run = sys.argv[1]
    tol, min_run, min_len = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    t0 = time.time()
    pool = json.loads((REPO / "runs" / f"{run}__wr_all_cut" / "oracle_budget.json").read_text())["pool"]
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    rows = annotations.solution(sorted(pool))
    tasks = [(r.well_id, r.curves, pool[r.well_id], r.zone, tol, min_run, min_len) for r in rows]
    with mp.Pool(procs, initializer=_init) as workers:
        got = {w: (o, n, a) for w, o, n, a in workers.imap(_oracle_well, tasks, chunksize=1)}
    print(
        f"split pool: {sum(n for _, n, _ in got.values())} candidates, {sum(a for _, _, a in got.values())} pieces "
        f"added ({time.time() - t0:.0f} s)",
        flush=True,
    )
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    scores = metric.score_per_well(rows, {w: o for w, (o, _, _) in got.items()})
    held = set(annotations.well_set("val60"))
    allw = float(np.mean([s for s in scores.values() if s is not None]))
    tune = float(np.mean([s for w, s in scores.items() if s is not None and w not in held]))
    val = float(np.mean([s for w, s in scores.items() if s is not None and w in held]))
    name = f"{run}__wr_split_t{round(tol)}_r{round(min_run)}_l{round(min_len)}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    JsonRunStore(REPO / "runs").save_scores(name, scores)
    print(f"split-pool recall oracle: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}; stored as run {name}")
    print(f"({time.time() - t0:.0f} s); D37 all_cut b12 0.8863")


if __name__ == "__main__":
    main()
