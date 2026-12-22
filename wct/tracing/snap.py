"""Snapping a traced curve's x to the printed line (IDEAS R5).

RowNet columns are bins of a stride-2 output on a crop resampled to 1,024 px, so its points can sit a few native
pixels off the ink. Each point keeps its row and moves to the centre of the nearest run of pixels of the curve's
own ink colour within ``window`` pixels on that row; a point with no such pixel stays where it is.
"""

from __future__ import annotations

import numpy as np

from wct.domain.curves import Curve
from wct.domain.types import ByteArray, FloatArray
from wct.tracing.colour import ink_colour


def snap_points(
    image: ByteArray, points: FloatArray, colour: FloatArray, window: int, max_distance: float
) -> FloatArray:
    """``points`` with each x moved to the centre of the nearest ink run of ``colour`` on its row.

    Args:
        image: ``(H, W, 3)`` RGB scan.
        points: ``(n, 2)`` ``[x, y]`` points in native pixels.
        colour: The curve's ink colour.
        window: Furthest a point moves, in pixels.
        max_distance: Largest RGB distance from ``colour`` that counts as ink.

    Returns:
        ``(n, 2)`` float64 points; y unchanged.
    """
    height, width = image.shape[:2]
    ys = np.clip(np.rint(points[:, 1]).astype(np.int64), 0, height - 1)
    x0 = np.rint(points[:, 0]).astype(np.int64)
    offsets = np.arange(-window, window + 1)
    cols = x0[:, None] + offsets[None]
    inside = (cols >= 0) & (cols < width)
    pix = image[ys[:, None], np.clip(cols, 0, width - 1)].astype(np.float64)
    ink = inside & (np.linalg.norm(pix - colour[None, None, :], axis=2) <= max_distance)
    found = ink.any(axis=1)
    dist = np.where(ink, np.abs(offsets)[None], 2 * window + 1)
    j = dist.argmin(axis=1)  # nearest ink offset index (ties: the left one)
    rows = np.arange(len(points))
    left = j.copy()
    right = j.copy()
    for _ in range(2 * window):
        step_l = (left > 0) & ink[rows, np.maximum(left - 1, 0)]
        step_r = (right < 2 * window) & ink[rows, np.minimum(right + 1, 2 * window)]
        if not (step_l.any() or step_r.any()):
            break
        left = left - step_l
        right = right + step_r
    centre = x0 + offsets[0] + (left + right) / 2.0
    out = points.astype(np.float64).copy()
    out[:, 0] = np.where(found, centre, points[:, 0])
    return out


def snap_curve(image: ByteArray, curve: Curve, window: int, max_distance: float = 80.0) -> Curve:
    """``curve`` with every point snapped to its own ink (``snap_points``); the colour is ``ink_colour``'s.

    Args:
        image: ``(H, W, 3)`` RGB scan.
        curve: The traced curve.
        window: Furthest a point moves, in pixels.
        max_distance: Largest RGB distance from the curve's colour that counts as ink.

    Returns:
        The snapped curve (same pieces and point count).
    """
    pts = np.concatenate(curve.pieces)
    ys = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, image.shape[0] - 1)
    xs = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, image.shape[1] - 1)
    colour = ink_colour(image, ys, xs)
    return Curve.from_pieces(snap_points(image, piece, colour, window, max_distance) for piece in curve.pieces)
