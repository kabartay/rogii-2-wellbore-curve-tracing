"""Why the recall oracle misses annotated curves a single candidate covers (OpenSpec ``covered-misses``).

D39's ``other`` term (0.0210): an annotated curve the oracle leaves unpaired although one candidate of the pool
recalls at least half of it. Per such curve and scored window:

- ``taken``: some candidate pairs with it (F at least 0.5), but every such candidate is a copy of a curve the oracle
  already pairs with another annotated curve: the metric pairs one to one, so two annotated curves on one stroke
  need two predicted curves there. Counted with the annotated curves' own overlap (share of the missed curve's
  points within 4 px of the annotated curve that took its candidate) and the oracle score if each were given a
  duplicate (one more pair at that F; D grows by 0.5).
- ``imprecise``: no candidate reaches F 0.5; split by the best-recall candidate's precision and by the share of its
  unmatched points that lie on another annotated curve (merged across curves) or on none.

Reads ``runs/<run>__wr_all_cut/oracle_budget.json`` (``oracle_budget.py``).

Usage: .venv/bin/python scripts/analysis/covered_misses.py <union run> [procs]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import TAU, _f_matrix, _load_metric
from oracle_budget import PAIR_F_MIN, scored_windows
from scipy.spatial import cKDTree

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout

REPO = Path(__file__).resolve().parents[2]
COUNTS = (
    "covered_missed",
    "taken",
    "taken_gt_overlap_ge_half",
    "imprecise",
    "imprecise_prec_lt_025",
    "imprecise_rest_on_other_gt",
)
_STATE: dict[str, Any] = {}


def _init() -> None:
    """Worker state: the metric module."""
    _STATE["metric"] = _load_metric()


def _near_share(tree: cKDTree | None, pts: np.ndarray) -> float:
    """Share of ``pts`` within 4 px of the tree's points."""
    if tree is None or len(pts) == 0:
        return 0.0
    d, _ = tree.query(pts, distance_upper_bound=TAU + 1e-9)
    return float(np.isfinite(d).mean())


def covered_well(task: tuple[str, str, str, str, str]) -> tuple[str, np.ndarray, np.ndarray]:
    """One well's counts (``COUNTS``) and, per scored window, the oracle score and the score with duplicates."""
    well, gt_cell, pred_cell, pool_cell, zone_cell = task
    metric = _STATE["metric"]
    pool_curves = metric._parse_curves(pool_cell, ValueError, "pool")
    pool_all = metric._Parts(pool_curves) if pool_curves else None
    counts = np.zeros(len(COUNTS))
    scores = []
    for sw in scored_windows(metric, gt_cell, pred_cell, zone_cell):
        paired = {c: (r, f) for r, c, f in sw.pairs}
        n_pairs, sum_f = len(paired), sum(f for _, f in paired.values())
        missed, spurious = len(sw.gs) - n_pairs, len(sw.ps) - n_pairs
        d = n_pairs + 0.5 * missed + 0.5 * spurious
        pool = pool_all.window(sw.zone) if pool_all is not None else []
        dup_f = 0.0
        n_dup = 0
        unpaired = [j for j in range(len(sw.gs)) if j not in paired]
        if pool and unpaired:
            f_pool, rec_pool = _f_matrix([sw.gs[j] for j in unpaired], pool)  # rows pool, columns unpaired gt
            for col, j in enumerate(unpaired):
                if rec_pool[:, col].max() < 0.5:
                    continue
                counts[0] += 1
                g = sw.gs[j]
                if f_pool[:, col].max() >= PAIR_F_MIN:
                    counts[1] += 1
                    n_dup += 1
                    dup_f += float(f_pool[:, col].max())
                    # The annotated curve whose pair holds the best candidate's stroke.
                    best = pool[int(f_pool[:, col].argmax())]
                    best_tree = cKDTree(best.pts)
                    holders = [c for c, (r, _) in paired.items() if _near_share(best_tree, sw.ps[r].pts) >= 0.5]
                    if holders:
                        overlap = max(_near_share(cKDTree(sw.gs[c].pts), g.pts) for c in holders)
                        counts[2] += overlap >= 0.5
                else:
                    counts[3] += 1
                    cand = pool[int(rec_pool[:, col].argmax())]
                    g_tree = cKDTree(g.pts)
                    d_c, _ = g_tree.query(cand.pts, distance_upper_bound=TAU + 1e-9)
                    precision = float(np.isfinite(d_c).mean())
                    counts[4] += precision < 0.25
                    rest = cand.pts[~np.isfinite(d_c)]
                    others = [h.pts for k, h in enumerate(sw.gs) if k != j]
                    counts[5] += _near_share(cKDTree(np.concatenate(others)) if others else None, rest) >= 0.5
        scores.append([sum_f / d, (sum_f + dup_f) / (d + 0.5 * n_dup)])
    return well, counts, np.array(scores)


def main() -> None:
    """Prints the covered misses' breakdown and the oracle score with duplicates for the taken ones."""
    run = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    t0 = time.time()
    cache = json.loads((REPO / "runs" / f"{run}__wr_all_cut" / "oracle_budget.json").read_text())
    oracle, pool = cache["oracle"], cache["pool"]
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(sorted(oracle))
    tasks = [(r.well_id, r.curves, oracle[r.well_id], pool[r.well_id], r.zone) for r in rows]
    with mp.Pool(procs, initializer=_init) as workers:
        got = list(workers.imap(covered_well, tasks))
    total = sum((c for _, c, _ in got), np.zeros(len(COUNTS)))
    per_well = np.array([s.mean(axis=0) for _, _, s in got if len(s)])
    print(f"{run} recall oracle, covered misses ({time.time() - t0:.0f} s):")
    for name, v in zip(COUNTS, total, strict=True):
        print(f"  {name:28s} {v:10.0f}")
    mean = per_well.mean(axis=0)
    print(f"  oracle {mean[0]:.4f}; with a duplicate for every taken curve {mean[1]:.4f} (+{mean[1] - mean[0]:.4f})")


if __name__ == "__main__":
    main()
