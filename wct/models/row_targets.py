"""Crops for the per-row curve model (RowNet) and their training targets.

A crop takes every column of the scan and a band of rows, scaled so the scan is ``width`` pixels wide (the same
factor on both axes). The network's output grid has one row per ``stride`` scaled rows and one column bin per
``stride`` scaled columns. ``RowCrop`` (``wct.domain.rows``) converts between native scan pixels and that grid;
``curve_targets`` gives each annotated curve's column (in bins, sub-bin precise) on every output row, NaN where the
curve is absent;
``zone_columns`` marks the output cells inside the evaluation zone, the only place where labels are complete.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from wct.domain.curves import Curve
from wct.domain.rows import CROP_ROWS, CROP_WIDTH, RowCrop, sample_rows
from wct.domain.types import BoolArray, ByteArray, Float32Array, FloatArray

Redraw = Callable[[ByteArray, np.random.Generator], ByteArray]  # a crop's native pixels in another scan style


def cut_crop(image: ByteArray, crop: RowCrop, redraw: Callable[[ByteArray], ByteArray] | None = None) -> ByteArray:
    """The crop's pixels, scaled to ``(rows, width, 3)`` uint8; rows past the scan's end are white.

    Args:
        image: ``(H, W, 3)`` uint8 RGB scan.
        crop: Where the crop sits.
        redraw: Applied to the crop's native pixels before scaling; may change their size.

    Returns:
        ``(crop.rows, crop.width, 3)`` uint8.
    """
    height = image.shape[0]
    a = int(np.floor(crop.top))
    b = int(np.ceil(crop.top + crop.native_rows))
    band = image[max(a, 0) : min(b, height)]
    pad_top, pad_bottom = max(0, -a), max(0, b - height)
    if pad_top or pad_bottom:
        band = np.pad(band, ((pad_top, pad_bottom), (0, 0), (0, 0)), constant_values=255)
    if redraw is not None:
        band = redraw(band)
    x = torch.from_numpy(np.array(band)).permute(2, 0, 1)[None].float()  # a copy: scans are read-only
    mode = "area" if band.shape[1] >= crop.width else "bilinear"
    y = F.interpolate(x, size=(crop.rows, crop.width), mode=mode)
    out: ByteArray = y[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
    return out


def curve_targets(curves: list[Curve], crop: RowCrop, min_rows: int = 4) -> Float32Array:
    """Column (in bins) of every curve present in the crop, on every output row.

    Args:
        curves: Annotated curves of the scan, native pixels.
        crop: Where the crop sits.
        min_rows: Curves present on fewer output rows are left out.

    Returns:
        ``(G, out_rows)`` float32 bin positions, NaN where the curve is absent; G is the number of curves kept.
    """
    centres = crop.row_centres()
    out = []
    for curve in curves:
        y0, y1 = curve.y_span
        if y1 < centres[0] or y0 > centres[-1]:
            continue
        x = sample_rows(curve, centres)
        if np.isfinite(x).sum() >= min_rows:
            out.append(crop.to_bins(x))
    if not out:
        return np.zeros((0, crop.out_rows), dtype=np.float32)
    return np.array(out, dtype=np.float32)


def zone_columns(rects: FloatArray, crop: RowCrop) -> BoolArray:
    """Output cells inside the evaluation zone.

    Args:
        rects: ``(n, 4)`` zone rectangles ``[x0, y0, x1, y1]`` in native pixels, bounds inclusive.
        crop: Where the crop sits.

    Returns:
        ``(out_rows, out_cols)`` bool, True where the cell centre lies in a rectangle.
    """
    ys = crop.row_centres()
    xs = crop.to_native(np.arange(crop.out_cols, dtype=np.float64))
    inside = np.zeros((crop.out_rows, crop.out_cols), dtype=bool)
    for x0, y0, x1, y1 in rects:
        rows = (ys >= y0) & (ys <= y1)
        cols = (xs >= x0) & (xs <= x1)
        inside |= rows[:, None] & cols[None, :]
    return inside


@dataclass(frozen=True)
class RowCropConfig:
    """How RowNet training crops are cut from one well.

    Attributes:
        per_well: Crops per well.
        rows: Scaled rows per crop.
        width: Scaled width of every crop.
        max_curves: Curves kept per crop (the number of slots); the rest are dropped.
    """

    per_well: int = 4
    rows: int = CROP_ROWS
    width: int = CROP_WIDTH
    max_curves: int = 32


def sample_row_crops(
    image: ByteArray,
    curves: list[Curve],
    rects: FloatArray,
    rng: np.random.Generator,
    cfg: RowCropConfig,
    style: Redraw | None = None,
) -> tuple[ByteArray, Float32Array, BoolArray]:
    """Training crops of one well, their targets and zone cells.

    Crop tops are uniform over the zone's depth range, so most crops hold annotated curves.

    Args:
        image: ``(H, W, 3)`` uint8 RGB scan.
        curves: The well's annotated curves, native pixels.
        rects: ``(n, 4)`` zone rectangles, native pixels.
        rng: Random generator (seeded per well by the caller).
        cfg: Crop settings.
        style: Applied to every crop's native pixels with ``rng``; None: crops stay as they are.

    Returns:
        ``(n, rows, width, 3)`` uint8 crops, ``(n, max_curves, rows / 2)`` float32 targets (NaN-padded;
        ``curve_targets``) and ``(n, rows / 2, width / 2)`` bool zone cells.
    """
    width = image.shape[1]
    probe = RowCrop.for_scan(width, 0.0, cfg.rows, cfg.width)
    span = probe.native_rows
    lo = float(rects[:, 1].min()) - 0.25 * span
    hi = max(lo, float(rects[:, 3].max()) - 0.75 * span)
    n = cfg.per_well
    images = np.empty((n, cfg.rows, cfg.width, 3), dtype=np.uint8)
    targets = np.full((n, cfg.max_curves, probe.out_rows), np.nan, dtype=np.float32)
    zones = np.empty((n, probe.out_rows, probe.out_cols), dtype=bool)
    redraw = None if style is None else lambda band: style(band, rng)
    for i in range(n):
        crop = RowCrop.for_scan(width, float(rng.uniform(lo, hi)), cfg.rows, cfg.width)
        images[i] = cut_crop(image, crop, redraw)
        t = curve_targets(curves, crop)[: cfg.max_curves]
        targets[i, : len(t)] = t
        zones[i] = zone_columns(rects, crop)
    return images, targets, zones
