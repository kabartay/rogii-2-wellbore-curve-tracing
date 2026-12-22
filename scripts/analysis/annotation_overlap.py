"""How often annotated curves run on top of each other, per training batch.

Colour layers (DESIGN D16) gain only where two annotated curves share a stroke. If batch 12 annotates such curves
more often than other batches, b12 overstates the layers' gain on test. Per batch (a sample of wells), this reports
curves per well and the share of annotated curve length (resampled at 2 px, inside the zone) lying within 4 px of
another annotated curve of the same well. Aggregates only.

Usage: .venv/bin/python scripts/analysis/annotation_overlap.py [wells per batch]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from miss_causes import _load_metric
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
TAU = 4.0


def _points(curve: list[np.ndarray]) -> np.ndarray:
    """Points every 2 px along a curve's pieces."""
    out = []
    for p in curve:
        if len(p) < 2:
            out.append(p)
            continue
        seg = np.hypot(*np.diff(p, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.arange(0.0, cum[-1] + 1e-9, 2.0)
        out.append(np.column_stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])]))
    return np.concatenate(out)


def _in_zone(pts: np.ndarray, zone: np.ndarray) -> np.ndarray:
    keep = np.zeros(len(pts), dtype=bool)
    for x0, y0, x1, y1 in zone:
        keep |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return pts[keep]


def well_stats(metric: object, curves_cell: str, zone_cell: str) -> tuple[int, float, float]:
    """(curves in zone, total length in zone, length within 4 px of another curve)."""
    zone = metric._parse_zone(zone_cell)  # type: ignore[attr-defined]
    curves = metric._parse_curves(curves_cell, ValueError, "gt")  # type: ignore[attr-defined]
    pts = [_in_zone(_points(c), zone) for c in curves]
    pts = [p for p in pts if len(p) >= 25]
    if len(pts) < 2:
        return len(pts), float(sum(len(p) for p in pts) * 2.0), 0.0
    trees = [cKDTree(p) for p in pts]
    shared = 0
    for i, p in enumerate(pts):
        near = np.zeros(len(p), dtype=bool)
        for j, t in enumerate(trees):
            if j != i:
                d, _ = t.query(p, distance_upper_bound=TAU + 1e-9)
                near |= np.isfinite(d)
        shared += int(near.sum())
    return len(pts), float(sum(len(p) for p in pts) * 2.0), float(shared * 2.0)


def main() -> None:
    """Prints per-batch curves per well and overlap share."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    metric = _load_metric()
    print(f"{'batch':6s} {'wells':>5s} {'curves/well':>12s} {'overlap share':>14s} {'wells >10% overlap':>19s}")
    for path in sorted((REPO / "data/raw").glob("train_curves_b*.csv")):
        df = pd.read_csv(path)
        df = df.sample(min(n, len(df)), random_state=0)
        stats = np.array([well_stats(metric, c, z) for c, z in zip(df["curves"], df["zone"], strict=True)])
        share_per_well = np.where(stats[:, 1] > 0, stats[:, 2] / np.maximum(stats[:, 1], 1), 0.0)
        print(
            f"{path.stem[-3:]:6s} {len(df):5d} {stats[:, 0].mean():12.2f} {stats[:, 2].sum() / stats[:, 1].sum():14.3f}"
            f" {np.mean(share_per_well > 0.10):19.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
