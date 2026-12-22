"""Loss budget of the window-level recall oracle (OpenSpec ``oracle-budget``).

The recall oracle (``window_recall_oracle.py``, D37) cuts every union candidate to the windows in which the metric
pairs it. Per scored window the metric's score is ``sum F / D`` with ``D = pairs + 0.5 missed + 0.5 spurious``, so
``1 - score`` splits exactly into:

- ``shape``: ``(pairs - sum F) / D``, pairs that are imperfect (F below 1);
- ``spurious``: ``0.5 spurious / D``;
- ``missed``: ``0.5 missed / D``, each missed annotated curve by its cause against the whole candidate pool:
  ``untraced`` (under half its points within 4 px of any candidate point), ``fragmented`` (covered, but no single
  candidate recalls half of it), ``other`` (one candidate recalls at least half of it, yet the oracle leaves it
  unpaired: merged into another curve's candidate or too imprecise).

Terms are averaged as the metric averages: over a well's scored windows, then over wells. A better tracer can win
back ``untraced``, ``fragmented`` and part of ``shape``; a better selection cannot.

``shape`` is split by what its unmatched points are (``SHAPE_PARTS``, the F gain over the window's pairs, ``/ D``):
a point beyond 4 px of its partner curve is ``offset`` if the partner has a point within 4 rows of its depth (both
trace that depth, apart in x) and ``coverage`` otherwise (one curve is too short or overshoots there); offset points
within ``NEAR`` (8 px) of the partner are ``offset_near`` (imprecise position), farther ones ``offset_far`` (the
prediction follows another stroke there). Each gain is F with that kind of point counted as matched, minus F; the
gains need not add up to ``shape``.

The oracle prediction and the candidate pool are cached in ``runs/<run>__wr_all_cut/oracle_budget.json``; a second
run reads them instead of selecting and labelling again.

Usage: .venv/bin/python scripts/analysis/oracle_budget.py <union run> <probability folder> <o> [procs]
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import TAU, WINDOW, _f_matrix, _load_metric
from oracle_select import pipeline_selection
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from spurious import curve_window_labels
from window_oracle import cut_to_paired

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore
from wct.domain.curves import encode_curves

REPO = Path(__file__).resolve().parents[2]
TERMS = ("shape", "spurious", "untraced", "fragmented", "other")
COUNTS = ("annotated", "pairs", "untraced", "fragmented", "other", "spurious")
SHAPE_PARTS = ("offset_near", "offset_far", "coverage")
NEAR = 2 * TAU
PAIR_F_MIN = 0.5
_STATE: dict[str, Any] = {}


def _init() -> None:
    """Worker state: the metric module (its curve parsing and window clipping)."""
    _STATE["metric"] = _load_metric()


def _labels(task: tuple[str, str, str, str]) -> tuple[str, dict[int, list[tuple[int, bool]]]]:
    """Per candidate index, ``(window, paired)`` with every candidate present."""
    well, gt, pred, zone = task
    return well, dict(curve_window_labels(_STATE["metric"], gt, pred, zone))


def _cause(g: Any, pool: list[Any], pool_tree: cKDTree | None) -> str:
    """Why an annotated curve no prediction pairs is missed, judged against the whole candidate pool."""
    if pool_tree is None:
        return "untraced"
    d, _ = pool_tree.query(g.pts, distance_upper_bound=TAU + 1e-9)
    if np.isfinite(d).mean() < 0.5:
        return "untraced"
    best = max(float(np.isfinite(c.tree.query(g.pts, distance_upper_bound=TAU + 1e-9)[0]).mean()) for c in pool)
    return "fragmented" if best < 0.5 else "other"


def _f(precision: float, recall: float) -> float:
    """The metric's F of a pair."""
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _point_kinds(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For ``a``'s points against curve ``b``: matched, near offset and far offset masks.

    A point is matched within 4 px of ``b``; otherwise it is an offset point if ``b`` traces its depth, near within
    ``NEAR`` px and far beyond.
    """
    d, _ = b.tree.query(a.pts)
    matched = d <= TAU + 1e-9
    ys = np.sort(b.pts[:, 1])
    lo = np.searchsorted(ys, a.pts[:, 1] - TAU, "left")
    hi = np.searchsorted(ys, a.pts[:, 1] + TAU, "right")
    offset = ~matched & (hi > lo)
    return matched, offset & (d <= NEAR), offset & (d > NEAR)


def shape_gains(g: Any, p: Any) -> tuple[float, float, float]:
    """F gains of one pair (annotated ``g``, predicted ``p``): near offset, far offset, coverage points matched."""
    mg, ng, fg = _point_kinds(g, p)
    mp_, np_, fp = _point_kinds(p, g)
    f = _f(float(mp_.mean()), float(mg.mean()))
    near = _f(float((mp_ | np_).mean()), float((mg | ng).mean()))
    far = _f(float((mp_ | fp).mean()), float((mg | fg).mean()))
    cov = _f(float((~(np_ | fp)).mean()), float((~(ng | fg)).mean()))
    return near - f, far - f, cov - f


@dataclass(frozen=True)
class ScoredWindow:
    """One scored window: its clipped zone, annotated and predicted curves, and the metric's pairs ``(pred, gt, F)``."""

    zone: np.ndarray
    gs: list[Any]
    ps: list[Any]
    pairs: list[tuple[int, int, float]]


def scored_windows(metric: Any, gt_cell: str, pred_cell: str, zone_cell: str) -> Iterator[ScoredWindow]:
    """The metric's scored windows of one well with their Hungarian pairs at F of at least ``PAIR_F_MIN``."""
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
        ps = p_all.window(zc) if p_all is not None else []
        pairs: list[tuple[int, int, float]] = []
        if ps:
            f, _ = _f_matrix(gs, ps)
            rows, cols = linear_sum_assignment(-f)
            pairs = [(int(r), int(c), float(f[r, c])) for r, c in zip(rows, cols, strict=True) if f[r, c] >= PAIR_F_MIN]
        yield ScoredWindow(zc, gs, ps, pairs)


def budget_well(task: tuple[str, str, str, str, str]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Per scored window of one well: the score, the loss terms (``TERMS``) and the counts (``COUNTS``).

    Args:
        task: Well id, annotated curves, predicted curves, the whole candidate pool (all three encoded) and zone.

    Returns:
        The well id, an array ``(windows, 1 + len(TERMS))`` (score, then terms), ``(windows, len(COUNTS))`` and
        ``(windows, len(SHAPE_PARTS))``.
    """
    well, gt_cell, pred_cell, pool_cell, zone_cell = task
    metric = _STATE["metric"]
    pool_curves = metric._parse_curves(pool_cell, ValueError, "pool")
    pool_all = metric._Parts(pool_curves) if pool_curves else None
    terms, counts, split = [], [], []
    for sw in scored_windows(metric, gt_cell, pred_cell, zone_cell):
        gs, ps = sw.gs, sw.ps
        paired = {c: f for _, c, f in sw.pairs}
        gains = np.zeros(len(SHAPE_PARTS))
        for r, c, _ in sw.pairs:
            gains += shape_gains(gs[c], ps[r])
        pool = pool_all.window(sw.zone) if pool_all is not None else []
        pool_tree = cKDTree(np.concatenate([c.pts for c in pool])) if pool else None
        causes = {"untraced": 0, "fragmented": 0, "other": 0}
        for j, g in enumerate(gs):
            if j not in paired:
                causes[_cause(g, pool, pool_tree)] += 1
        n_pairs, sum_f = len(paired), sum(paired.values())
        missed, spurious = len(gs) - n_pairs, len(ps) - n_pairs
        d = n_pairs + 0.5 * missed + 0.5 * spurious
        terms.append(
            [
                sum_f / d,
                (n_pairs - sum_f) / d,
                0.5 * spurious / d,
                0.5 * causes["untraced"] / d,
                0.5 * causes["fragmented"] / d,
                0.5 * causes["other"] / d,
            ]
        )
        counts.append([len(gs), n_pairs, causes["untraced"], causes["fragmented"], causes["other"], spurious])
        split.append(gains / d)
    return well, np.array(terms), np.array(counts, dtype=np.float64), np.array(split)


def main() -> None:
    """Prints the oracle's loss budget and checks its per-well score against the stored oracle run."""
    run, folder = sys.argv[1], sys.argv[2]
    o = float(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    t0 = time.time()
    oracle, pool = _oracle_and_pool(run, folder, o, procs, t0)
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(sorted(oracle))
    with mp.Pool(procs, initializer=_init) as workers:
        tasks = [(r.well_id, r.curves, oracle[r.well_id], pool[r.well_id], r.zone) for r in rows]
        got = {w: (t, c, sp) for w, t, c, sp in workers.imap(budget_well, tasks)}
    print(f"budget: {time.time() - t0:.0f} s", flush=True)
    stored = JsonRunStore(REPO / "runs").scores(f"{run}__wr_all_cut")
    per_well = {w: t.mean(axis=0) for w, (t, _, _) in got.items() if len(t)}
    diff = max(abs(per_well[w][0] - float(s)) for w, s in stored.items() if s is not None)
    mean = np.mean(list(per_well.values()), axis=0)
    print(f"{run} recall oracle, {len(per_well)} wells: score {mean[0]:.4f} (max per-well difference to the stored")
    print(f"  oracle run {diff:.2e}); loss {1 - mean[0]:.4f} =")
    for name, v in zip(TERMS, mean[1:], strict=True):
        print(f"  {name:11s} {v:.4f}")
    split = np.mean([sp.mean(axis=0) for _, _, sp in got.values() if len(sp)], axis=0)
    print("  shape split (F gain / D):")
    for name, v in zip(SHAPE_PARTS, split, strict=True):
        print(f"  {name:11s} {v:.4f}")
    windows = np.vstack([c for _, c, _ in got.values() if len(c)])
    print(f"  per scored window ({len(windows)}):")
    for name, v in zip(COUNTS, windows.mean(axis=0), strict=True):
        print(f"  {name:11s} {v:.3f}")


def _oracle_and_pool(run: str, folder: str, o: float, procs: int, t0: float) -> tuple[dict[str, str], dict[str, str]]:
    """The encoded oracle prediction and candidate pool per well, from the cache or selected and labelled anew."""
    cache = REPO / "runs" / f"{run}__wr_all_cut" / "oracle_budget.json"
    if cache.exists():
        got = json.loads(cache.read_text())
        return got["oracle"], got["pool"]
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    print(f"selection: {time.time() - t0:.0f} s; {sum(len(v) for v in sel.curves.values())} candidates", flush=True)
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(sel.ids)
    pool = {w: encode_curves(sel.curves[w]) for w in sel.ids}
    with mp.Pool(procs, initializer=_init) as workers:
        labels = dict(workers.imap(_labels, [(r.well_id, r.curves, pool[r.well_id], r.zone) for r in rows]))
    print(f"labels: {time.time() - t0:.0f} s", flush=True)
    oracle = {w: encode_curves(cut_to_paired(sel.curves[w], labels[w])) for w in sel.ids}
    cache.write_text(json.dumps({"oracle": oracle, "pool": pool}))
    return oracle, pool


if __name__ == "__main__":
    main()
