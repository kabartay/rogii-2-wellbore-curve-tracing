"""Snapping traced points to the printed line (wct.tracing.snap)."""

from __future__ import annotations

import numpy as np

from wct.domain.curves import Curve
from wct.tracing.snap import snap_curve, snap_points

RED = np.array([200.0, 20.0, 20.0])


def _scan(lines: dict[tuple[int, int], tuple[int, int, int]], height: int = 20, width: int = 60) -> np.ndarray:
    """White scan with vertical lines: ``{(x_from, x_to): rgb}`` over every row."""
    image = np.full((height, width, 3), 255, np.uint8)
    for (a, b), rgb in lines.items():
        image[:, a : b + 1] = rgb
    return image


def test_points_move_to_the_centre_of_the_nearest_ink_run() -> None:
    image = _scan({(30, 32): (200, 20, 20)})
    pts = np.array([[27.0, 5.0], [35.4, 6.0]])
    out = snap_points(image, pts, RED, window=5, max_distance=80.0)
    np.testing.assert_allclose(out[:, 0], [31.0, 31.0])
    np.testing.assert_allclose(out[:, 1], [5.0, 6.0])


def test_points_without_ink_in_the_window_stay() -> None:
    image = _scan({(50, 51): (200, 20, 20)})
    pts = np.array([[20.3, 3.0]])
    out = snap_points(image, pts, RED, window=4, max_distance=80.0)
    np.testing.assert_allclose(out, pts)


def test_other_colours_are_not_ink() -> None:
    image = _scan({(22, 22): (20, 20, 200), (28, 28): (200, 20, 20)})
    out = snap_points(image, np.array([[23.0, 1.0]]), RED, window=6, max_distance=80.0)
    np.testing.assert_allclose(out[0, 0], 28.0)


def test_runs_at_the_window_edge_are_centred_within_it() -> None:
    image = _scan({(10, 40): (200, 20, 20)})
    out = snap_points(image, np.array([[25.0, 0.0]]), RED, window=3, max_distance=80.0)
    np.testing.assert_allclose(out[0, 0], 25.0)


def test_curve_colour_is_measured_on_the_curve() -> None:
    image = _scan({(15, 16): (20, 20, 200), (30, 31): (200, 20, 20)})
    curve = Curve.from_pieces([[[29.0, y] for y in range(0, 10)], [[33.0, y] for y in range(12, 20)]])
    snapped = snap_curve(image, curve, window=4)
    assert len(snapped.pieces) == 2
    np.testing.assert_allclose(np.concatenate(snapped.pieces)[:, 0], 30.5)
