"""Source features of a union of RowNet and mask curves (wct.tracing.union_features)."""

from __future__ import annotations

import numpy as np

from wct.domain.curves import Curve
from wct.tracing.union_features import MASK_SOURCE, UNION_FEATURE_NAMES, source_features, twin_cover


def _line(x: float, y0: float, y1: float) -> Curve:
    return Curve.from_json([[x, y0], [x, y1]])


def test_twins_from_the_other_source_cover_each_other() -> None:
    rownet_twin, mask_twin = _line(100, 0, 1000), _line(101, 0, 1000)
    lone_rownet, short_mask = _line(500, 0, 1000), _line(100, 0, 250)
    split_rownet, upper_half, lower_half = _line(800, 0, 1000), _line(800, 0, 500), _line(800, 500, 1000)
    curves = [rownet_twin, lone_rownet, mask_twin, short_mask, split_rownet, upper_half, lower_half]
    f = source_features(curves, np.array([0, 0, -1, -1, 0, -1, -1]))
    col = {name: f[:, k] for k, name in enumerate(UNION_FEATURE_NAMES)}
    assert col["src_rownet"].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert col["cross_near"][2] == 1.0  # the mask twin lies on the RowNet twin
    assert col["cross_best_share"][2] == 1.0
    assert col["cross_near"][1] == 0.0  # nothing from the other source near the lone RowNet curve
    assert col["cross_best_share"][0] == 1.0  # the mask twin covers the RowNet twin
    assert col["cross_near"][4] == 1.0  # two mask halves cover the split RowNet curve together...
    assert 0.45 < col["cross_best_share"][4] < 0.55  # ...but each only about half of it
    assert col["cross_near_longer"][3] == 1.0  # the short mask curve lies on a longer RowNet curve
    assert col["cross_near_longer"][0] == 0.0  # the mask twin is no longer than the RowNet twin


def test_no_curves_and_one_source_only() -> None:
    assert source_features([], np.zeros(0, dtype=np.int64)).shape == (0, len(UNION_FEATURE_NAMES))
    f = source_features([_line(10, 0, 100), _line(10, 0, 100)], np.array([0, 0]))
    assert (f[:, 1:] == 0.0).all()


def test_twin_cover_is_pairwise_and_between_sources_only():
    curves = [_line(100, 0, 1000), _line(101, 0, 1000), _line(100, 0, 250), _line(500, 0, 100)]
    m = twin_cover(curves, np.array([0, -1, -1, 0]))
    assert m.shape == (4, 4)
    assert m[0, 1] == m[1, 0] == 1.0
    assert 0.2 < m[0, 2] < 0.3
    assert m[2, 0] == 1.0
    assert m[1, 2] == 0.0  # same source
    assert m[3].sum() == m[:, 3].sum() == 0.0


def test_two_rownet_decodings_are_separate_sources() -> None:
    first, second, mask = _line(100, 0, 1000), _line(101, 0, 1000), _line(500, 0, 1000)
    curves = [first, second, mask]
    source = np.array([0, 1, MASK_SOURCE])
    f = source_features(curves, source)
    col = {name: f[:, k] for k, name in enumerate(UNION_FEATURE_NAMES)}
    assert col["src_rownet"].tolist() == [1.0, 1.0, 0.0]
    assert col["cross_best_share"][0] == col["cross_best_share"][1] == 1.0  # the two RowNets' twins see each other
    m = twin_cover(curves, source)
    assert m[0, 1] == m[1, 0] == 1.0
    assert m[2].sum() == 0.0
