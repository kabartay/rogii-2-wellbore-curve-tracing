"""Slot tracks of several RowNets on the same crop, merged into one set (IDEAS R10).

Slots have no fixed identity, so each further network's slots are matched one-to-one to the running merge's with the
cost ``merge_flipped`` uses for flip test-time augmentation: averaged over rows, the presence difference plus, where
both are present, their column distance in units of ``scale`` bins (capped at 1). Either side is padded with absent
slots first, so a slot only one network keeps is averaged with absence and its presence falls by that share.
Matched slots get the mean presence and the presence-weighted mean column. Works on stored tracks (column and
presence per row), not on the networks' distributions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from wct.domain.errors import ConfigurationError
from wct.domain.types import Float32Array

Tracks = tuple[Float32Array, Float32Array]


def _pad(x: Float32Array, p: Float32Array, k: int) -> Tracks:
    """``x`` and ``p`` with absent slots appended up to ``k`` slots."""
    extra = k - len(x)
    if extra <= 0:
        return x, p
    rows = x.shape[1]
    return (
        np.concatenate([x, np.zeros((extra, rows), np.float32)]),
        np.concatenate([p, np.zeros((extra, rows), np.float32)]),
    )


def match_slots(a: Tracks, b: Tracks, scale: float = 8.0) -> tuple[Tracks, Tracks]:
    """``a`` and ``b`` padded to the same slot count, with ``b``'s slots reordered to pair with ``a``'s.

    Args:
        a: ``(k, R)`` columns in bins and presence of one crop's slots.
        b: The same for another network on the same crop.
        scale: Column distance, in bins, that costs as much as a full presence mismatch.

    Returns:
        ``a`` and the reordered ``b``, both ``(max(k_a, k_b), R)``.

    Raises:
        ConfigurationError: If the two cover different numbers of rows.
    """
    if a[0].shape[1] != b[0].shape[1]:
        raise ConfigurationError(f"slot tracks of {a[0].shape[1]} and {b[0].shape[1]} rows cannot be merged")
    k = max(len(a[0]), len(b[0]))
    xa, pa = _pad(*a, k)
    xb, pb = _pad(*b, k)
    if k == 0:
        return (xa, pa), (xb, pb)
    both = np.minimum(pa[:, None], pb[None])
    far = np.minimum(np.abs(xa[:, None] - xb[None]) / scale, 1.0)
    cost = (np.abs(pa[:, None] - pb[None]) + both * far).mean(axis=-1)
    rows, cols = linear_sum_assignment(cost)
    order = cols[np.argsort(rows)]
    return (xa, pa), (xb[order], pb[order])


def _apart(x: Float32Array, p: Float32Array, xo: Float32Array, po: Float32Array, max_gap: float) -> np.ndarray:
    """Per matched pair, whether their columns lie more than ``max_gap`` bins apart.

    The gap is the mean over rows where both are present (presence 0.3 or more); pairs that never overlap are not
    apart.
    """
    both = (p >= 0.3) & (po >= 0.3)
    gap = np.where(both, np.abs(x - xo), 0.0).sum(axis=1) / np.maximum(both.sum(axis=1), 1)
    out: np.ndarray = gap > max_gap
    return out


def merge_crop(sets: list[Tracks], scale: float = 8.0, max_gap: float | None = None) -> Tracks:
    """One crop's slot tracks from several networks merged into one set.

    The first set fixes the slot order; each further set is matched to the running merge, which then holds the
    mean presence and the presence-weighted mean column of the sets merged so far.

    Args:
        sets: Per network, ``(k, R)`` columns in bins and presence of the crop's kept slots.
        scale: See ``match_slots``.
        max_gap: If set, a matched pair whose columns lie more than this many bins apart (mean over rows where both
            are present) is not averaged: the further set's slot becomes a slot of its own.

    Returns:
        ``(k, R)`` merged columns and presence (``k`` at least the largest input's).

    Raises:
        ConfigurationError: If ``sets`` is empty or the sets cover different numbers of rows.
    """
    if not sets:
        raise ConfigurationError("no slot tracks to merge")
    x, p = (a.astype(np.float32) for a in sets[0])
    weight = p.copy()  # running sum of presence
    wx = x * p  # running sum of presence x column
    for n, other in enumerate(sets[1:], start=2):
        (x, p), (xo, po) = match_slots((x, p), other, scale)
        k = len(x)
        weight, wx = _pad(weight, wx, k)
        if max_gap is not None:
            apart = _apart(x, p, xo, po, max_gap)
            if apart.any():
                # The further slot joins as its own slot (with nothing merged so far); its partner gets absence.
                x = np.concatenate([x, xo[apart]])
                weight = np.concatenate([weight, np.zeros_like(xo[apart])])
                wx = np.concatenate([wx, np.zeros_like(xo[apart])])
                xo = np.concatenate([np.where(apart[:, None], 0.0, xo), xo[apart]]).astype(np.float32)
                po = np.concatenate([np.where(apart[:, None], 0.0, po), po[apart]]).astype(np.float32)
        weight = weight + po
        wx = wx + po * xo
        # Where no network is present, keep the previous column (its value does not matter).
        x = np.where(weight > 0, wx / np.maximum(weight, 1e-12), x).astype(np.float32)
        p = (weight / n).astype(np.float32)
    return x, p


def merge_scans(
    scans: list[list[Tracks]], keep_presence: float = 0.3, keep_rows: int = 4, max_gap: float | None = None
) -> list[Tracks]:
    """Every crop of one scan merged across networks, keeping slots as the RowNet kernel does.

    Args:
        scans: Per network, the scan's per-crop tracks (``wct.adapters.row_tracks.load_tracks``).
        keep_presence: A merged slot is kept when its presence reaches this on at least ``keep_rows`` rows
            (``wct.models.row_infer.predict_tracks``' defaults).
        keep_rows: See ``keep_presence``.
        max_gap: See ``merge_crop``.

    Returns:
        Per crop, the merged ``(x_bins, presence)`` of its kept slots.

    Raises:
        ConfigurationError: If the networks' tracks have different numbers of crops.
    """
    counts = {len(s) for s in scans}
    if len(counts) != 1:
        raise ConfigurationError(f"tracks with different crop counts {sorted(counts)} cannot be merged")
    out: list[Tracks] = []
    for crop in zip(*scans, strict=True):
        x, p = merge_crop(list(crop), max_gap=max_gap)
        keep = (p >= keep_presence).sum(axis=1) >= keep_rows
        out.append((x[keep], p[keep]))
    return out
