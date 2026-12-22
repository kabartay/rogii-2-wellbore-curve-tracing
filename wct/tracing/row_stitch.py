"""Slot tracks of overlapping crops -> curves of the whole scan (RowNet decoding, IDEAS N4).

A crop's slots carry no identity beyond the crop. Tracks of consecutive crops are joined when they agree in the
rows the crops share: the cost of a pair is the median x distance over the shared rows where both are present,
pairs are assigned one-to-one (Hungarian), and a pair is joined when that distance is small enough. Joined tracks
form chains; each chain contributes, from each of its crops, the rows up to the middle of the overlap, so no row is
written twice. A chain becomes one curve whose pieces are its runs of present rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

from wct.domain.curves import Curve
from wct.domain.rows import RowTiling, curve_from_rows, present_runs
from wct.domain.types import Float32Array, FloatArray


@dataclass(frozen=True)
class StitchConfig:
    """Decoding settings.

    Attributes:
        presence: A slot is present on a row when its presence is at least this.
        max_dx: Largest median x distance (native px) at which two tracks are joined.
        min_shared: Fewest shared present rows for two tracks to be compared.
        min_rows: Tracks present on fewer rows of their crop are dropped before joining.
        smooth: If above 1, x is replaced by its running median over this many rows (odd) within each run of
            present rows; removes rows where a slot hops to another curve and back.
        max_step: If positive, a curve's piece ends where x still jumps by more than this (native px) between
            consecutive present rows, so a slot that switches curves does not draw the switch.
    """

    presence: float = 0.5
    max_dx: float = 6.0
    min_shared: int = 4
    min_rows: int = 4
    smooth: int = 0
    max_step: float = 0.0


@dataclass(frozen=True)
class RowCurve:
    """A decoded curve and what the decoder knows about it.

    Attributes:
        curve: The curve, native pixels.
        presence: Mean presence over its present rows.
        rows: Number of present output rows.
        presence_p10: 10th percentile of presence over its present rows.
        presence_min: Smallest presence over its present rows.
        crops: Number of crops its chain of joined tracks spans.
        span_rows: Output rows from its first to its last present row, both included.
        row_y: Native row of every present output row, ascending (IDEAS K2c: presence along a part of the curve).
        row_presence: Presence on those rows.
    """

    curve: Curve
    presence: float
    rows: int
    presence_p10: float = 0.0
    presence_min: float = 0.0
    crops: int = 1
    span_rows: int = 0
    row_y: FloatArray = field(default_factory=lambda: np.zeros(0), compare=False, repr=False)
    row_presence: FloatArray = field(default_factory=lambda: np.zeros(0), compare=False, repr=False)


def _links(a: FloatArray, b: FloatArray, overlap: int, cfg: StitchConfig) -> list[tuple[int, int]]:
    """One-to-one joins between tracks ``a`` (upper crop) and ``b`` (lower crop), native x with NaN absent."""
    if not len(a) or not len(b):
        return []
    xa, xb = a[:, -overlap:], b[:, :overlap]
    both = np.isfinite(xa)[:, None, :] & np.isfinite(xb)[None, :, :]
    diff = np.abs(xa[:, None, :] - xb[None, :, :])
    diff = np.where(both, diff, np.nan)
    shared = both.sum(axis=2)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(shared[..., None] > 0, diff, 0.0), axis=2)
    cost = np.where(shared >= cfg.min_shared, med, 1e6)
    ia, ib = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ia, ib, strict=True) if cost[i, j] <= cfg.max_dx]


def _running_median(x: FloatArray, size: int) -> FloatArray:
    """Running median of ``x`` over ``size`` rows, within each run of finite entries (NaN rows stay NaN)."""
    out = x.copy()
    for a, b in present_runs(x):
        if b - a >= 3:
            out[a:b] = median_filter(x[a:b], size=min(size, b - a), mode="nearest")
    return out


def stitch(
    tiling: RowTiling, tracks: list[tuple[Float32Array, Float32Array]], cfg: StitchConfig | None = None
) -> list[RowCurve]:
    """Curves of a scan from the slot tracks of its crops.

    Args:
        tiling: The crops' layout (``tiling.crops()`` order).
        tracks: Per crop, ``(x_bins, presence)`` arrays of shape ``(k, R)`` (``slot_tracks``; k may differ per crop).
        cfg: Decoding settings.

    Returns:
        The decoded curves.
    """
    cfg = cfg or StitchConfig()
    crops = tiling.crops()[: len(tracks)]
    xs: list[FloatArray] = []
    ps: list[FloatArray] = []
    for crop, (bins, presence) in zip(crops, tracks, strict=True):
        x = crop.to_native(bins.astype(np.float64))
        x = np.where(presence >= cfg.presence, x, np.nan)
        keep = np.isfinite(x).sum(axis=1) >= cfg.min_rows
        xs.append(x[keep])
        ps.append(presence[keep].astype(np.float64))
    ov, step = tiling.out_overlap, tiling.out_step
    nxt: dict[tuple[int, int], tuple[int, int]] = {}
    has_prev: set[tuple[int, int]] = set()
    for i in range(len(xs) - 1):
        for a, b in _links(xs[i], xs[i + 1], ov, cfg):
            nxt[(i, a)] = (i + 1, b)
            has_prev.add((i + 1, b))
    y = tiling.global_rows(len(xs))
    out: list[RowCurve] = []
    half = ov // 2
    for i, x in enumerate(xs):
        for k in range(len(x)):
            if (i, k) in has_prev:
                continue
            gx = np.full(len(y), np.nan)
            gp = np.zeros(len(y))
            node: tuple[int, int] | None = (i, k)
            first = True
            n_crops = 0
            while node is not None:
                n_crops += 1
                ci, ck = node
                link = nxt.get(node)
                lo = 0 if first else half
                hi = xs[ci].shape[1] - (ov - half if link is not None else 0)
                gx[ci * step + lo : ci * step + hi] = xs[ci][ck, lo:hi]
                gp[ci * step + lo : ci * step + hi] = ps[ci][ck, lo:hi]
                node, first = link, False
            present = np.isfinite(gx)
            if cfg.smooth > 1:
                gx = _running_median(gx, cfg.smooth)
            curve = curve_from_rows(gx, y, max_step=cfg.max_step)
            if curve is not None:
                at = np.flatnonzero(present)
                pp = gp[present]
                out.append(
                    RowCurve(
                        curve,
                        float(pp.mean()),
                        int(present.sum()),
                        float(np.percentile(pp, 10)),
                        float(pp.min()),
                        n_crops,
                        int(at[-1] - at[0] + 1),
                        np.asarray(y, dtype=np.float64)[present],
                        pp,
                    )
                )
    return out


def strongest(curves: list[RowCurve], limit: int = 300) -> list[RowCurve]:
    """At most ``limit`` curves (the metric's per-well cap), strongest first by presence x present rows."""
    return sorted(curves, key=lambda c: -c.presence * c.rows)[:limit]
