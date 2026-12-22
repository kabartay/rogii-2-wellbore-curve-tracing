import json

import numpy as np
import pytest

from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.domain.errors import AnnotationError


def test_gaps_split_pieces_and_round_trip():
    data = [[10, 0], [12, 50], None, [15, 400], [14, 450]]
    curve = Curve.from_json(data)
    assert len(curve.pieces) == 2
    assert curve.to_json() == data
    assert curve.n_points == 4


def test_leading_trailing_and_double_gaps_are_dropped():
    curve = Curve.from_json([None, [1, 2], [3, 4], None, None, [5, 6], [7, 8], None])
    assert [len(p) for p in curve.pieces] == [2, 2]


def test_length_ignores_gaps():
    curve = Curve.from_json([[0, 0], [0, 10], None, [100, 100], [100, 103]])
    assert curve.length == pytest.approx(13.0)
    assert curve.longest_piece == pytest.approx(10.0)


def test_to_json_rounds_to_whole_pixels():
    curve = Curve.from_pieces([np.array([[1.4, 2.6], [3.5, 4.49]])])
    assert curve.to_json() == [[1, 3], [4, 4]]


def test_pieces_are_read_only():
    curve = Curve.from_json([[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="read-only"):
        curve.pieces[0][0, 0] = 5


@pytest.mark.parametrize("cell", [None, float("nan"), "", "  ", "[]"])
def test_empty_cells(cell):
    assert parse_curves(cell, "w") == []


@pytest.mark.parametrize(
    ("cell", "message"),
    [
        ("{", "not valid JSON"),
        ('{"a": 1}', "expected a list of curves"),
        ("[5]", "w curve 0: expected a list"),
        ('[[[1, "x"]]]', "not \\[x, y\\] numbers"),
        ("[[[1, 2, 3]]]", "not \\[x, y\\] pairs"),
        ("[[null]]", "no point"),
    ],
)
def test_parse_errors_name_the_well_and_curve(cell, message):
    with pytest.raises(AnnotationError, match=message):
        parse_curves(cell, "w")


def test_encode_is_compact_json():
    curves = [Curve.from_json([[1, 2], [3, 4], None, [5, 6], [7, 8]]), Curve.from_json([[0, 0], [0, 9]])]
    text = encode_curves(curves)
    assert " " not in text
    assert json.loads(text) == [[[1, 2], [3, 4], None, [5, 6], [7, 8]], [[0, 0], [0, 9]]]


def test_within_windows_cuts_at_window_boundaries():
    curve = Curve.from_pieces([[[0, 0], [100, 4000]]])  # windows 0, 1, 2 of 1,600 rows
    middle = curve.within_windows({1}, 1600)
    assert middle is not None
    np.testing.assert_allclose(middle.pieces[0], [[40, 1600], [80, 3200]])
    ends = curve.within_windows({0, 2}, 1600)
    assert ends is not None
    assert len(ends.pieces) == 2
    np.testing.assert_allclose(ends.pieces[0], [[0, 0], [40, 1600]])
    np.testing.assert_allclose(ends.pieces[1], [[80, 3200], [100, 4000]])
    assert curve.within_windows(set(), 1600) is None
    whole = curve.within_windows({0, 1, 2}, 1600)
    assert whole is not None
    np.testing.assert_allclose(whole.pieces[0][[0, -1]], curve.pieces[0][[0, -1]])
    assert len(whole.pieces) == 1


def test_within_windows_keeps_vertices_and_single_points():
    curve = Curve.from_pieces([[[5, 100], [6, 200], [7, 1700]], [[9, 3300]]])
    first = curve.within_windows({0}, 1600)
    assert first is not None
    np.testing.assert_allclose(first.pieces[0][:2], [[5, 100], [6, 200]])
    assert first.pieces[0][-1][1] == 1600
    single = curve.within_windows({2}, 1600)
    assert single is not None
    np.testing.assert_allclose(single.pieces[0], [[9, 3300]])


def test_by_window_equals_within_windows_of_each_window():
    rng = np.random.default_rng(0)
    ys = np.cumsum(rng.uniform(0, 400, 40))
    xs = rng.uniform(0, 50, 40)
    curve = Curve.from_pieces([np.column_stack([xs[:25], ys[:25]]), np.column_stack([xs[25:], ys[25:]])])
    parts = curve.by_window(1600)
    assert sorted(parts) == list(range(int(ys[0] // 1600), int(ys[-1] // 1600) + 1))
    for k, part in parts.items():
        alone = curve.within_windows({k}, 1600)
        assert alone is not None
        assert len(part.pieces) == len(alone.pieces)
        for a, b in zip(part.pieces, alone.pieces, strict=True):
            np.testing.assert_allclose(a, b)
