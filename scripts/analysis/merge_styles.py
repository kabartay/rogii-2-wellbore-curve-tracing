"""Line style of same-colour merged pairs: does ink coverage along the curve tell them apart?

For every window, every annotated curve left unmatched because the predicted curve covering most of it is paired
with another annotated curve ("merged" in miss_causes.py) is compared with that other curve. For pairs of the same
ink colour (RGB distance at most 60) it reports the ink coverage of both: the share of the curve's 1 px samples
whose darkest pixel within 1 px is within RGB distance 80 of the curve's ink colour. A solid line covers about 1,
a dashed one about half, a dotted one less.

Usage: .venv/bin/python scripts/analysis/merge_styles.py <run> [max_wells]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.images import TiffImages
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


def _coverage(image: np.ndarray, pts: np.ndarray, colour: np.ndarray) -> float:
    """Share of samples whose darkest pixel within 1 px is within RGB distance 80 of ``colour``."""
    xy = np.rint(pts).astype(int)
    off = np.array([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)])
    cand = xy[:, None, :] + off[None, :, :]
    cand[..., 0] = cand[..., 0].clip(0, image.shape[1] - 1)
    cand[..., 1] = cand[..., 1].clip(0, image.shape[0] - 1)
    pix = image[cand[..., 1], cand[..., 0]].astype(float)
    dist = np.linalg.norm(pix - colour[None, None, :], axis=2).min(axis=1)
    return float((dist <= 80).mean())


def main() -> None:
    """Prints the coverage difference of same-colour merged pairs."""
    run = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    layout = DataLayout(REPO / "data/raw")
    traced = JsonRunStore(REPO / "runs").traced(run)
    ids = sorted(traced)[:limit]
    metric = _load_metric()
    images = TiffImages(layout)
    cov: list[tuple[float, float]] = []
    for row in CsvAnnotations(layout).solution(ids):
        image = images.image(row.well_id)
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
                    ca, cb = _colour(image, g.pts), _colour(image, other.pts)
                    if np.linalg.norm(ca - cb) <= 60:
                        cov.append((_coverage(image, g.pts, ca), _coverage(image, other.pts, cb)))
    c = np.array(cov)
    diff = np.abs(c[:, 0] - c[:, 1])
    print(f"{run}: {len(c)} same-colour merged pairs over {len(ids)} wells")
    print(
        "coverage quantiles 10/25/50/75/90%:",
        " ".join(f"{v:.2f}" for v in np.quantile(c.ravel(), [0.1, 0.25, 0.5, 0.75, 0.9])),
    )
    print(
        "pair |coverage difference| quantiles:",
        " ".join(f"{v:.2f}" for v in np.quantile(diff, [0.1, 0.25, 0.5, 0.75, 0.9])),
    )
    for t in (0.1, 0.2, 0.3):
        print(f"share of pairs differing by > {t}: {(diff > t).mean():.2f}")


if __name__ == "__main__":
    main()
