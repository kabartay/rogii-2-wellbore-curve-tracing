"""Geometry of merged pairs: do the two annotated curves touch, overlap, or stay apart in the window?

For every window, every annotated curve left unmatched because the predicted curve covering most of it is paired
with another annotated curve ("merged" in miss_causes.py) is compared with that other curve inside the window:
the smallest distance between them, and the share of the unmatched curve's points within 4 px of the other one
(overlap: the strokes lie on top of each other, so no pixel map can separate them there).

Usage: .venv/bin/python scripts/analysis/merge_geometry.py <run> [max_wells]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from miss_causes import WINDOW, _f_matrix, _load_metric

REPO = Path(__file__).resolve().parents[2]


def _colour(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Median ink colour along a curve: at every point the darkest pixel within 2 px (annotations sit off the ink)."""
    xy = np.rint(pts[:: max(1, len(pts) // 400)]).astype(int)
    off = np.array([(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)])
    cand = xy[:, None, :] + off[None, :, :]
    cand[..., 0] = cand[..., 0].clip(0, image.shape[1] - 1)
    cand[..., 1] = cand[..., 1].clip(0, image.shape[0] - 1)
    pix = image[cand[..., 1], cand[..., 0]].astype(float)
    darkest = pix[np.arange(len(pix)), pix.sum(axis=2).argmin(axis=1)]
    out: np.ndarray = np.median(darkest, axis=0)
    return out


def main() -> None:
    """Prints quantiles of the distance and overlap of merged pairs."""
    run = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    layout = DataLayout(REPO / "data/raw")
    traced = JsonRunStore(REPO / "runs").traced(run)
    ids = sorted(traced)[:limit]
    metric = _load_metric()
    geo: list[tuple[float, float]] = []
    for row in CsvAnnotations(layout).solution(ids):
        zone = metric._parse_zone(row.zone)
        g_all = metric._Parts(metric._parse_curves(row.curves, ValueError, "g"))
        pred = metric._parse_curves(traced[row.well_id].curves, ValueError, "p")
        if not pred:
            continue
        p_all = metric._Parts(pred)
        for ya in np.arange(math.floor(zone[:, 1].min() / WINDOW) * WINDOW, zone[:, 3].max(), WINDOW):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], ya)
            zc[:, 3] = np.minimum(zc[:, 3], ya + WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            gs = g_all.window(zc) if len(zc) else []
            ps = p_all.window(zc) if gs else []
            if not gs or not ps:
                continue
            f, rec = _f_matrix(gs, ps)
            rows, cols = linear_sum_assignment(-f)
            paired = {int(r): int(c) for r, c in zip(rows, cols, strict=True) if f[r, c] >= 0.5}
            for j, g in enumerate(gs):
                if j in paired.values():
                    continue
                best = int(np.argmax(rec[:, j]))
                if best in paired and rec[best, j] >= 0.5:
                    other = gs[paired[best]]
                    d, _ = other.tree.query(g.pts)
                    geo.append((float(d.min()), float((d <= 4.0).mean())))
    g = np.array(geo)
    print(f"{run}: {len(g)} merged pairs over {len(ids)} wells")
    print(
        "min distance quantiles 10/25/50/75/90%:",
        " ".join(f"{v:.1f}" for v in np.quantile(g[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9])),
    )
    print(
        "overlap share quantiles 10/25/50/75/90%:",
        " ".join(f"{v:.2f}" for v in np.quantile(g[:, 1], [0.1, 0.25, 0.5, 0.75, 0.9])),
    )
    for label, m in (
        ("apart (min distance > 20 px)", g[:, 0] > 20),
        ("touch, little overlap (min <= 4, overlap < 0.2)", (g[:, 0] <= 4) & (g[:, 1] < 0.2)),
        ("overlap >= 0.5", g[:, 1] >= 0.5),
    ):
        print(f"  {label}: {m.mean():.2f}")


if __name__ == "__main__":
    main()
