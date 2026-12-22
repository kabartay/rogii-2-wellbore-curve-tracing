"""Cutting stretches a curve shares with a likelier curve (IDEAS K7, OpenSpec ``twin-cut``).

D41: 79% of the recall oracle's far-offset points lie on another annotated curve: a candidate follows its own curve,
then runs along a neighbour's stroke for a stretch. Where two output curves run within ``tol`` px of each other for
at least ``min_run`` px, the metric pairs at most one of them with that stroke; the stretch of the less likely curve
only lowers its precision. Twin suppression (``suppress_twins``) removes whole curves; this removes stretches.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from wct.domain.curves import Curve
from wct.domain.types import BoolArray, FloatArray
from wct.tracing.layers import _resample

STEP = 1.0  # px between the points a curve is compared at


def _dense(piece: FloatArray) -> FloatArray:
    """Points every ``STEP`` px along a piece, ending at its last vertex."""
    dense = _resample(piece, STEP)
    if not np.array_equal(dense[-1], piece[-1]):
        dense = np.vstack([dense, piece[-1:]])
    return dense


def _long_runs(mask: BoolArray, min_len: int) -> BoolArray:
    """``mask`` with its runs of ``True`` shorter than ``min_len`` cleared."""
    out = np.zeros_like(mask)
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if b - a >= min_len:
            out[a:b] = True
    return out


def cut_shared_stretches(curves: list[Curve], chance: FloatArray, tol: float, min_run: float) -> list[Curve | None]:
    """The curves, likeliest first, each with the stretches it shares with an already kept curve cut out.

    A stretch is shared when at least ``min_run`` px of consecutive points (every ``STEP`` px along the polyline) lie
    within ``tol`` px of a kept curve's points. A curve with no shared stretch is returned unchanged; a cut curve is
    returned as its resampled points with the stretches removed (left-over single points dropped); a curve with nothing
    left is None.

    Args:
        curves: The curves of one well's depth window (or any set compared together).
        chance: Their chances; ties keep the given order.
        tol: Largest distance in px at which a point lies on another curve.
        min_run: Shortest shared stretch that is cut, in px.

    Returns:
        Per input curve, in order: what is left of it, or None.
    """
    min_len = max(1, round(min_run / STEP))
    kept: dict[int, Curve] = {}
    kept_points: list[FloatArray] = []
    for i in np.argsort(-np.asarray(chance), kind="stable"):
        curve = curves[int(i)]
        if not kept_points:
            kept[int(i)] = curve
            kept_points.extend(_dense(p) for p in curve.pieces)
            continue
        tree = cKDTree(np.concatenate(kept_points))
        pieces: list[FloatArray] = []
        changed = False
        for piece in curve.pieces:
            dense = _dense(piece)
            d, _ = tree.query(dense, distance_upper_bound=tol + 1e-9)
            shared = _long_runs(np.isfinite(d), min_len)
            if not shared.any():
                pieces.append(piece)
                continue
            changed = True
            edges = np.diff(np.concatenate([[0], (~shared).astype(np.int8), [0]]))
            pieces.extend(
                dense[a:b]
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
                if b - a >= 2  # the metric needs two points per curve
            )
        if not pieces:
            continue
        out = Curve.from_pieces(pieces) if changed else curve
        kept[int(i)] = out
        kept_points.extend(_dense(p) for p in out.pieces)
    return [kept.get(i) for i in range(len(curves))]


def split_at_shared(curves: list[Curve], tol: float, min_run: float, min_len: float, k: int = 24) -> list[Curve]:
    """Pieces of every curve, split where a stretch it shares with another curve begins or ends (IDEAS K9).

    A curve's point is shared when one of its ``k`` nearest points among all curves' points (every ``STEP`` px)
    within ``tol`` px belongs to another curve; shared runs shorter than ``min_run`` px are ignored. Each curve
    piece is cut at the ends of its shared runs into alternating unshared and shared stretches; stretches shorter
    than ``min_len`` px are dropped, and a curve with no shared run gives no pieces.

    Args:
        curves: One well's candidates.
        tol: Largest distance in px at which a point lies on another curve.
        min_run: Shortest shared stretch that splits a curve, in px.
        min_len: Shortest piece returned, in px.
        k: Neighbours looked at per point (a curve's own points within ``tol`` fill about ``2 tol / STEP`` of them).

    Returns:
        The pieces, curve after curve, top to bottom as traced.
    """
    dense = [[_dense(p) for p in c.pieces] for c in curves]
    flat = [d for per_curve in dense for d in per_curve]
    if len(curves) < 2 or not flat:
        return []
    owner = np.concatenate([np.full(len(d), i) for i, per_curve in enumerate(dense) for d in per_curve])
    tree = cKDTree(np.concatenate(flat))
    min_points = max(1, round(min_run / STEP))
    min_piece = max(2, round(min_len / STEP))
    out: list[Curve] = []
    for i, per_curve in enumerate(dense):
        for pts in per_curve:
            dist, idx = tree.query(pts, k=min(k, len(owner)), distance_upper_bound=tol + 1e-9)
            found = np.isfinite(dist)
            other = np.zeros(idx.shape, bool)
            other[found] = owner[idx[found]] != i
            shared = _long_runs(other.any(axis=1), min_points)
            if not shared.any():
                continue
            change = np.flatnonzero(np.diff(shared.astype(np.int8))) + 1
            for a, b in itertools.pairwise([0, *change.tolist(), len(pts)]):
                if b - a >= min_piece:
                    out.append(Curve.from_pieces([pts[a:b]]))
    return out
