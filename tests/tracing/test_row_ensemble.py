"""Merging several RowNets' slot tracks of one crop (wct.tracing.row_ensemble)."""

from __future__ import annotations

import numpy as np
import pytest

from wct.domain.errors import ConfigurationError
from wct.tracing.row_ensemble import match_slots, merge_crop, merge_scans

R = 16


def _slots(*cols: float, presence: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([np.full(R, c, np.float32) for c in cols]) if cols else np.zeros((0, R), np.float32)
    return x, np.full(x.shape, presence, np.float32)


def test_a_set_merged_with_itself_is_unchanged() -> None:
    a = _slots(10.0, 50.0, 90.0)
    x, p = merge_crop([a, a])
    np.testing.assert_allclose(x, a[0])
    np.testing.assert_allclose(p, a[1])


def test_slots_pair_whatever_their_order() -> None:
    a = _slots(10.0, 50.0)
    b = _slots(52.0, 12.0)
    (_, _), (xb, _) = match_slots(a, b)
    np.testing.assert_allclose(xb[:, 0], [12.0, 52.0])
    x, p = merge_crop([a, b])
    np.testing.assert_allclose(x[:, 0], [11.0, 51.0])
    np.testing.assert_allclose(p, 1.0)


def test_column_is_presence_weighted() -> None:
    a = _slots(10.0, presence=0.9)
    b = _slots(20.0, presence=0.3)
    x, p = merge_crop([a, b])
    np.testing.assert_allclose(x[0, 0], (0.9 * 10 + 0.3 * 20) / 1.2, rtol=1e-6)
    np.testing.assert_allclose(p[0, 0], 0.6, rtol=1e-6)


def test_a_slot_only_one_network_keeps_loses_half_its_presence() -> None:
    a = _slots(10.0, 50.0)
    b = _slots(11.0)
    x, p = merge_crop([a, b])
    assert len(x) == 2
    np.testing.assert_allclose(sorted(p[:, 0]), [0.5, 1.0])
    np.testing.assert_allclose(x[np.argmin(p[:, 0]), 0], 50.0)


def test_three_networks_average_equally() -> None:
    x, p = merge_crop([_slots(10.0), _slots(13.0), _slots(16.0)])
    np.testing.assert_allclose(x[0, 0], 13.0, rtol=1e-6)
    np.testing.assert_allclose(p[0, 0], 1.0)


def test_empty_crops_merge_to_empty() -> None:
    x, p = merge_crop([_slots(), _slots()])
    assert x.shape == (0, R)
    assert p.shape == (0, R)


def test_scan_merge_keeps_slots_as_the_kernel_does() -> None:
    a = [_slots(10.0, 50.0, presence=0.5)]
    b = [_slots(10.0, presence=0.5)]
    merged = merge_scans([a, b])
    assert len(merged) == 1
    np.testing.assert_allclose(merged[0][0][:, 0], [10.0])  # the lone slot at 0.25 presence is dropped


def test_mismatched_crop_counts_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="crop counts"):
        merge_scans([[_slots(1.0)], [_slots(1.0), _slots(2.0)]])


def test_mismatched_rows_are_refused() -> None:
    other = (np.zeros((1, R + 1), np.float32), np.ones((1, R + 1), np.float32))
    with pytest.raises(ConfigurationError, match="rows"):
        match_slots(_slots(1.0), other)


def test_pairs_far_apart_stay_separate_with_a_gap_limit() -> None:
    a = _slots(10.0)
    b = _slots(30.0)
    x, p = merge_crop([a, b], max_gap=4.0)
    np.testing.assert_allclose(sorted(x[:, 0]), [10.0, 30.0])
    np.testing.assert_allclose(p, 0.5)
    x, _ = merge_crop([a, _slots(12.0)], max_gap=4.0)
    np.testing.assert_allclose(x[:, 0], [11.0])
