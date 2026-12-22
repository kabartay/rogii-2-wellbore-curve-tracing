"""Joining slot tracks of overlapping crops (wct.tracing.row_stitch)."""

from __future__ import annotations

import numpy as np
import pytest

from wct.domain.rows import RowTiling
from wct.tracing.row_features import ROW_FEATURE_NAMES, row_curve_features
from wct.tracing.row_stitch import StitchConfig, stitch


def test_tracks_join_across_crops_whatever_their_slot() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=850)
    crops = tiling.crops()
    assert len(crops) == 2
    r = crops[0].out_rows
    line = np.full(r, 100.0, dtype=np.float32)
    other = np.full(r, 300.0, dtype=np.float32)
    ones = np.ones(r, dtype=np.float32)
    first = (np.stack([line, other]), np.stack([ones, ones]))
    second = (np.stack([other, line]), np.stack([ones, ones]))
    curves = stitch(tiling, [first, second])
    assert len(curves) == 2
    spans = sorted(c.curve.y_span for c in curves)
    assert all(b - a > 800 for a, b in spans)


def test_absent_rows_split_pieces() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=400)
    r = tiling.crops()[0].out_rows
    x = np.full((1, r), 50.0, dtype=np.float32)
    p = np.ones((1, r), dtype=np.float32)
    p[0, 100:120] = 0.0
    (curve,) = stitch(tiling, [(x, p)])
    assert len(curve.curve.pieces) == 2
    assert curve.rows == r - 20


def test_decoded_curves_carry_presence_and_chain_statistics() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=850)
    r = tiling.crops()[0].out_rows
    x = np.full((1, r), 100.0, dtype=np.float32)
    p = np.ones((1, r), dtype=np.float32)
    p[0, :10] = 0.6
    (curve,) = stitch(tiling, [(x, p), (x.copy(), np.ones((1, r), dtype=np.float32))])
    assert curve.crops == 2
    assert curve.presence_min == pytest.approx(0.6, abs=1e-6)
    assert curve.presence_min <= curve.presence_p10
    assert curve.presence < 1.0
    assert curve.span_rows == curve.rows


def test_row_features_follow_the_names() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=400)
    r = tiling.crops()[0].out_rows
    x = np.stack([np.full(r, 50.0), np.full(r, 400.0)]).astype(np.float32)
    p = np.ones((2, r), dtype=np.float32)
    p[1, 100:120] = 0.0
    p[1, 200:] = 0.0
    curves = stitch(tiling, [(x, p)])
    f = row_curve_features(curves, len(tiling.global_rows(1)))
    assert f.shape == (2, len(ROW_FEATURE_NAMES))
    fill = f[:, ROW_FEATURE_NAMES.index("row_fill")]
    assert sorted(fill.round(3)) == [round(180 / 200, 3), 1.0]
    assert row_curve_features([], 10).shape == (0, len(ROW_FEATURE_NAMES))


def test_smoothing_removes_hops_and_max_step_cuts_switches() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=400)
    r = tiling.crops()[0].out_rows
    x = np.full((1, r), 50.0, dtype=np.float32)
    x[0, 40] = x[0, 80] = 300.0  # single-row hops to another curve
    x[0, 150:] = 300.0  # the slot switches curves for good
    p = np.ones((1, r), dtype=np.float32)
    (plain,) = stitch(tiling, [(x, p)])
    assert len(plain.curve.pieces) == 1
    (cut,) = stitch(tiling, [(x, p)], StitchConfig(max_step=50.0))
    assert len(cut.curve.pieces) == 4  # the two one-row hops are cut out and dropped (min_points 2)
    (smooth,) = stitch(tiling, [(x, p)], StitchConfig(smooth=5, max_step=50.0))
    assert len(smooth.curve.pieces) == 2
    assert smooth.rows == plain.rows == r


def test_decoded_curves_keep_presence_per_present_row() -> None:
    tiling = RowTiling(scan_width=1024, scan_height=400)
    r = tiling.crops()[0].out_rows
    x = np.full((1, r), 50.0, dtype=np.float32)
    p = np.full((1, r), 0.8, dtype=np.float32)
    p[0, 100:120] = 0.0
    (curve,) = stitch(tiling, [(x, p)])
    assert len(curve.row_y) == len(curve.row_presence) == curve.rows
    assert np.all(np.diff(curve.row_y) > 0)
    np.testing.assert_allclose(curve.row_presence, 0.8, atol=1e-6)
    top, bottom = curve.curve.y_span
    assert curve.row_y[0] == pytest.approx(top)
    assert curve.row_y[-1] == pytest.approx(bottom)
