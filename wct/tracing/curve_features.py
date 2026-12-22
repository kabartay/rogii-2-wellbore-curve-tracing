"""Per-curve features for deciding which traced curves to submit (IDEAS T2).

Every traced curve of a well gets a fixed-length feature vector from its geometry, the probability map along it,
the scan's ink along it, and its relation to the well's other curves. A classifier trained on scored runs turns
the vector into the chance that the curve is paired by the metric; ``ClassifiedTracer`` keeps curves whose chance
clears a threshold derived from the metric (DESIGN D18).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from wct.domain.curves import Curve
from wct.domain.scan import ScanKind
from wct.domain.types import ByteArray, FloatArray
from wct.tracing.colour import ink_colour, ink_coverage

SAMPLE_STEP_PX = 4.0
NEAR_PX = 4.0
FEATURE_NAMES: tuple[str, ...] = (
    "length",
    "y_span",
    "n_pieces",
    "longest_share",
    "prob_mean",
    "prob_p10",
    "prob_p50",
    "x_mean_rel",
    "x_std",
    "roughness",
    "overlap_any",
    "overlap_longer",
    "ink_r",
    "ink_g",
    "ink_b",
    "ink_saturation",
    "ink_value",
    "ink_coverage",
    "well_curves",
    "length_rank",
    "image_width",
    "image_height",
    "scan_palette",
    "scan_bilevel",
)


def curve_samples(curve: Curve, step: float = SAMPLE_STEP_PX) -> FloatArray:
    """Points about every ``step`` pixels along all pieces of a curve, as ``(n, 2)`` x, y."""
    out = []
    for piece in curve.pieces:
        if len(piece) < 2:
            out.append(piece)
            continue
        seg = np.hypot(*np.diff(piece, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.arange(0.0, cum[-1] + 1e-9, step)
        out.append(np.column_stack([np.interp(t, cum, piece[:, 0]), np.interp(t, cum, piece[:, 1])]))
    pts: FloatArray = np.concatenate(out)
    return pts


def curve_features(curves: list[Curve], prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> FloatArray:
    """Feature matrix of a well's traced curves, one row per curve in ``FEATURE_NAMES`` order.

    Args:
        curves: The well's traced curves, in pixel coordinates of ``prob`` and ``image``.
        prob: ``(H, W)`` uint8 probability map.
        image: ``(H, W, 3)`` uint8 RGB scan.
        kind: How the scan was stored (palette scans mislead colour layers; D18).

    Returns:
        ``(len(curves), len(FEATURE_NAMES))`` float64 features; an empty ``(0, n)`` array for no curves.
    """
    n = len(curves)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    if n == 0:
        return out
    height, width = prob.shape
    pts = [curve_samples(c) for c in curves]
    trees = [cKDTree(p) for p in pts]
    lengths = np.array([c.length for c in curves])
    rank = lengths.argsort().argsort() / max(n - 1, 1)
    for i, (curve, p) in enumerate(zip(curves, pts, strict=True)):
        xs = np.clip(np.rint(p[:, 0]).astype(np.int64), 0, width - 1)
        ys = np.clip(np.rint(p[:, 1]).astype(np.int64), 0, height - 1)
        pr = prob[ys, xs].astype(np.float64)
        near_any = np.zeros(len(p), dtype=bool)
        near_longer = np.zeros(len(p), dtype=bool)
        for j, tree in enumerate(trees):
            if j == i:
                continue
            d, _ = tree.query(p, distance_upper_bound=NEAR_PX + 1e-9)
            hit = np.isfinite(d)
            near_any |= hit
            if lengths[j] > lengths[i]:
                near_longer |= hit
        dy = np.abs(np.diff(p[:, 1])).sum()
        dx = np.abs(np.diff(p[:, 0])).sum()
        ink = ink_colour(image, ys, xs)
        mx, mn = ink.max() / 255.0, ink.min() / 255.0
        y0, y1 = curve.y_span
        out[i] = (
            curve.length,
            y1 - y0,
            len(curve.pieces),
            curve.longest_piece / max(curve.length, 1e-9),
            pr.mean(),
            np.percentile(pr, 10),
            np.percentile(pr, 50),
            p[:, 0].mean() / width,
            p[:, 0].std(),
            dx / max(dy, 1e-9),
            near_any.mean(),
            near_longer.mean(),
            ink[0],
            ink[1],
            ink[2],
            0.0 if mx == 0 else (mx - mn) / mx,
            mx,
            ink_coverage(image, ys, xs, ink),
            n,
            rank[i],
            width,
            height,
            float(kind is ScanKind.PALETTE),
            float(kind in (ScanKind.BILEVEL, ScanKind.GREY)),
        )
    return out
