"""Tests for cutting shared stretches (``wct.tracing.shared_cut``)."""

from __future__ import annotations

import numpy as np

from wct.domain.curves import Curve
from wct.tracing.shared_cut import cut_shared_stretches, split_at_shared


def _vertical(x: float, y0: float, y1: float) -> Curve:
    """A straight vertical curve at ``x`` from row ``y0`` to ``y1``."""
    return Curve.from_pieces([[[x, y0], [x, y1]]])


def test_disjoint_curves_are_unchanged() -> None:
    a, b = _vertical(0, 0, 200), _vertical(50, 0, 200)
    out = cut_shared_stretches([a, b], np.array([0.9, 0.5]), tol=4, min_run=20)
    assert out == [a, b]


def test_shared_stretch_is_cut_from_the_less_likely_curve() -> None:
    likely = _vertical(0, 0, 300)
    # Runs on its own stroke at x 40, joins the likely curve's stroke for rows 100-200, then returns.
    jumper = Curve.from_pieces([[[40, 0], [40, 90], [0, 100], [0, 200], [40, 210], [40, 300]]])
    out = cut_shared_stretches([jumper, likely], np.array([0.4, 0.9]), tol=4, min_run=20)
    assert out[1] == likely
    cut = out[0]
    assert cut is not None
    assert len(cut.pieces) == 2
    rest = np.concatenate(cut.pieces)
    assert not ((np.abs(rest[:, 0]) <= 1) & (rest[:, 1] > 110) & (rest[:, 1] < 190)).any()
    assert rest[:, 1].min() == 0
    assert rest[:, 1].max() == 300


def test_short_contact_is_kept() -> None:
    likely = _vertical(0, 0, 300)
    crossing = Curve.from_pieces([[[-150, 0], [150, 300]]])  # within 4 px of x 0 for about 11 px
    out = cut_shared_stretches([likely, crossing], np.array([0.9, 0.4]), tol=4, min_run=20)
    assert out == [likely, crossing]


def test_fully_shared_curve_is_dropped() -> None:
    likely, twin = _vertical(0, 0, 300), _vertical(2, 0, 300)
    out = cut_shared_stretches([twin, likely], np.array([0.3, 0.8]), tol=4, min_run=20)
    assert out == [None, likely]


def test_single_point_leftovers_are_dropped() -> None:
    likely = _vertical(0, 0, 300)
    # Shares all but its last half pixel with the likely curve: the 1-point leftover must not survive.
    stub = Curve.from_pieces([[[1, 0], [1, 300.5]]])
    out = cut_shared_stretches([likely, stub], np.array([0.9, 0.4]), tol=4, min_run=20)
    assert out[1] is None or all(len(p) >= 2 for p in out[1].pieces)


def test_split_at_shared_gives_alternating_pieces() -> None:
    likely = _vertical(0, 0, 300)
    jumper = Curve.from_pieces([[[40, 0], [40, 90], [0, 100], [0, 200], [40, 210], [40, 300]]])
    pieces = split_at_shared([likely, jumper], tol=4, min_run=20, min_len=50)
    spans = sorted((round(p.y_span[0]), round(p.y_span[1])) for p in pieces)
    # likely: rows 0-~100 unshared, ~100-200 shared, ~200-300 unshared; jumper the same three by its own path.
    assert len(pieces) == 6
    assert spans[0][0] == 0
    assert spans[-1][1] == 300


def test_split_at_shared_ignores_disjoint_curves() -> None:
    assert split_at_shared([_vertical(0, 0, 300), _vertical(50, 0, 300)], tol=4, min_run=20, min_len=50) == []
