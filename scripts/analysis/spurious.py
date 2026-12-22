"""What the unpaired (spurious) predicted curves of a scored run look like, against the paired ones.

Every predicted curve gets, over the 1,600-row windows of its well: the windows where the matching pairs it, and
the windows where it is left unpaired. Per curve it also records its total length, the y extent, and the mean
probability of the run's map along it. The report shows feature quantiles for mostly-paired and mostly-spurious
curves, and for simple thresholds how many spurious and paired curve-windows a filter would remove.

Usage: .venv/bin/python scripts/analysis/spurious.py <run> <probability folder> [max_wells]
"""

from __future__ import annotations

import collections
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import WINDOW, _f_matrix, _load_metric
from scipy.optimize import linear_sum_assignment

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.images import PngProbabilities
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]


def curve_window_labels(metric: Any, gt_cell: str, pred_cell: str, zone_cell: str) -> dict[int, list[tuple[int, bool]]]:
    """Per predicted curve index: ``(window index, paired)`` for every scored window it enters.

    Window ``k`` holds rows ``[k * WINDOW, (k + 1) * WINDOW]``; only windows with an annotated curve are scored.
    """
    return {
        i: [(k, g >= 0) for k, g in wins]
        for i, wins in curve_window_matches(metric, gt_cell, pred_cell, zone_cell).items()
    }


def curve_window_matches(metric: Any, gt_cell: str, pred_cell: str, zone_cell: str) -> dict[int, list[tuple[int, int]]]:
    """Per predicted curve index: ``(window index, annotated curve it is paired with or -1)`` per scored window.

    The annotated curve is its index among the window's annotated curves (the same for every prediction of the well).
    """
    out: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    zone = metric._parse_zone(zone_cell)
    g_all = metric._Parts(metric._parse_curves(gt_cell, ValueError, "gt"))
    pred = metric._parse_curves(pred_cell, ValueError, "pred")
    if not pred:
        return out
    p_all = metric._Parts(pred)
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
        idx, ps = [], []
        for i, sp in enumerate(p_all.curves):
            if sp.ys[-1] < zc[:, 1].min() or sp.ys[0] > zc[:, 3].max():
                continue
            c = metric._prepare_sampled([sp], zc)
            if c is not None:
                idx.append(i)
                ps.append(c)
        if not ps:
            continue
        f, _ = _f_matrix(gs, ps)
        rows, cols = linear_sum_assignment(-f)
        paired = {int(r): int(c) for r, c in zip(rows, cols, strict=True) if f[r, c] >= 0.5}
        for k, i in enumerate(idx):
            out[i].append((round(ya / WINDOW), paired.get(k, -1)))
    return out


def curve_windows(metric: Any, gt_cell: str, pred_cell: str, zone_cell: str) -> dict[int, list[int]]:
    """Per predicted curve index: [paired windows, unpaired windows]."""
    out: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for i, labels in curve_window_labels(metric, gt_cell, pred_cell, zone_cell).items():
        for _, paired in labels:
            out[i][0 if paired else 1] += 1
    return out


def curve_features(pieces: list[np.ndarray], prob: np.ndarray) -> tuple[float, float, float]:
    """Total length, y extent and mean probability along the curve's vertices and segment midpoints."""
    length = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in pieces)
    ys = np.concatenate([p[:, 1] for p in pieces])
    samples = []
    for p in pieces:
        seg = np.diff(p, axis=0)
        n = np.maximum(1, np.ceil(np.linalg.norm(seg, axis=1) / 4).astype(int))
        for a, d, m in zip(p[:-1], seg, n, strict=True):
            t = np.arange(m)[:, None] / m
            samples.append(a + t * d)
    pts = np.concatenate(samples) if samples else np.concatenate(pieces)
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, prob.shape[1] - 1)
    y = np.clip(np.round(pts[:, 1]).astype(int), 0, prob.shape[0] - 1)
    return length, float(ys.max() - ys.min()), float(prob[y, x].mean())


def main() -> None:
    """Prints feature quantiles and threshold trade-offs."""
    run, folder = sys.argv[1], Path(sys.argv[2])
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    traced = JsonRunStore(REPO / "runs").traced(run)
    ids = sorted(traced)[:limit]
    rows = CsvAnnotations(DataLayout(REPO / "data/raw")).solution(ids)
    probs = PngProbabilities(folder)
    metric = _load_metric()
    feats, paired, spurious = [], [], []
    for row in rows:
        cell = traced[row.well_id].curves
        windows = curve_windows(metric, row.curves, cell, row.zone)
        prob = probs.probability(row.well_id)
        for i, curve in enumerate(metric._parse_curves(cell, ValueError, "pred")):
            if i not in windows:
                continue
            feats.append(curve_features(curve, prob))
            paired.append(windows[i][0])
            spurious.append(windows[i][1])
    f = np.array(feats)
    pw, sw = np.array(paired), np.array(spurious)
    print(
        f"{run}: {len(rows)} wells, {len(f)} curves in scored windows; paired windows {pw.sum()}, spurious {sw.sum()}"
    )
    names = ("length", "y_extent", "mean_prob")
    for label, mask in (("mostly paired", pw > sw), ("mostly spurious", sw >= pw)):
        q = np.percentile(f[mask], [10, 25, 50, 75, 90], axis=0)
        print(f"  {label} ({mask.sum()} curves)")
        for j, n in enumerate(names):
            print(f"    {n:10s} " + " ".join(f"{v:9.1f}" for v in q[:, j]))
    for j, n in enumerate(names):
        for t in np.percentile(f[:, j], [10, 20, 30, 40, 50]):
            drop = f[:, j] < t
            print(f"  drop {n} < {t:9.1f}: spurious -{sw[drop].sum():5d}  paired -{pw[drop].sum():5d}")


if __name__ == "__main__":
    main()
