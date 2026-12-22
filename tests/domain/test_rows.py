"""Curves to rows and back (wct.domain.rows)."""

from __future__ import annotations

import numpy as np

from wct.domain.curves import Curve
from wct.domain.rows import curve_from_rows, present_runs, sample_rows


def test_sample_rows_interpolates_and_marks_absent_rows() -> None:
    curve = Curve.from_pieces([[[10, 0], [20, 10]], [[50, 20], [50, 30]]])
    x = sample_rows(curve, np.array([0.0, 5.0, 10.0, 15.0, 25.0, 40.0]))
    np.testing.assert_allclose(x[:3], [10.0, 15.0, 20.0])
    assert np.isnan(x[3])
    assert np.isnan(x[5])
    assert x[4] == 50.0


def test_sideways_jump_keeps_first_crossing() -> None:
    curve = Curve.from_pieces([[[100, 0], [100, 10], [5, 10], [5, 20]]])
    x = sample_rows(curve, np.array([10.0, 15.0]))
    assert x[0] == 100.0
    assert x[1] == 5.0


def test_upward_segment_is_sampled() -> None:
    curve = Curve.from_pieces([[[0, 10], [10, 0]]])
    np.testing.assert_allclose(sample_rows(curve, np.array([0.0, 10.0])), [10.0, 0.0])


def test_round_trip_splits_runs_into_pieces() -> None:
    rows = np.arange(6, dtype=np.float64)
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, np.nan])
    curve = curve_from_rows(x, rows)
    assert curve is not None
    assert [p.tolist() for p in curve.pieces] == [[[1, 0], [2, 1]], [[4, 3], [5, 4]]]
    assert curve_from_rows(np.full(3, np.nan), rows[:3]) is None
    assert curve_from_rows(np.array([1.0, np.nan, 2.0]), rows[:3]) is None


def test_present_runs_split_at_gaps_and_optionally_at_jumps():
    x = np.array([np.nan, 1.0, 2.0, 90.0, 91.0, np.nan, 5.0])
    assert present_runs(x) == [(1, 5), (6, 7)]
    assert present_runs(x, max_step=50.0) == [(1, 3), (3, 5), (6, 7)]
    assert present_runs(np.array([3.0, 4.0])) == [(0, 2)]
    assert present_runs(np.full(3, np.nan)) == []
    assert present_runs(np.zeros(0)) == []


def test_curve_from_rows_cuts_jumps_only_when_asked():
    rows = np.arange(6, dtype=np.float64)
    x = np.array([1.0, 2.0, 3.0, 400.0, 401.0, 402.0])
    assert len(curve_from_rows(x, rows).pieces) == 1
    pieces = curve_from_rows(x, rows, max_step=50.0).pieces
    assert [len(p) for p in pieces] == [3, 3]
