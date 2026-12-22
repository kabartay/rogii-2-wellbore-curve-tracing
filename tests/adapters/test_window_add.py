"""Per-window addition of dropped candidates (wct.adapters.window_add)."""

import numpy as np
import pytest

from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.window_add import ADD_FEATURE_NAMES, BoostedWindowAdd
from wct.adapters.window_cut import BoostedWindowCut
from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.tracing.window_features import WINDOW_FEATURE_NAMES


class _NoRowNet:
    def presence_rows(self, well_id, curves):
        return [None] * len(curves)


class _FlatMap:
    name = "flat"

    def probability(self, well_id):
        return np.full((4000, 512), 128, np.uint8)


def _cut():
    """A part model that calls a part paired when it covers more than 1,000 rows of its window."""
    rng = np.random.default_rng(0)
    x = np.zeros((400, 1 + len(WINDOW_FEATURE_NAMES)))
    x[:, 1] = rng.uniform(0, 1600, 400)
    paired = x[:, 1] > 1000
    model = BoostedCurveScorer.train(
        x, np.column_stack([paired, ~paired]).astype(float), ("length", *WINDOW_FEATURE_NAMES)
    )
    return BoostedWindowCut(model, 0.5)


def _adder():
    """An addition model that calls a part a new pair when it is long and no output part covers it."""
    rng = np.random.default_rng(1)
    names = ("length", *ADD_FEATURE_NAMES)
    x = np.zeros((600, len(names)))
    rows, cover = names.index("win_rows"), names.index("rival_cover")
    x[:, rows] = rng.uniform(0, 1600, 600)
    x[:, cover] = rng.uniform(0, 1, 600)
    paired = (x[:, rows] > 1000) & (x[:, cover] < 0.5)
    return BoostedCurveScorer.train(x, np.column_stack([paired, ~paired]).astype(float), names)


def test_adds_long_uncovered_parts_of_dropped_candidates_only():
    kept = Curve.from_pieces([[[10, 0], [10, 1600]]])
    twin = Curve.from_pieces([[[12, 0], [12, 1600]]])  # dropped, covered by the kept curve
    new = Curve.from_pieces([[[300, 0], [300, 3000]]])  # dropped: 1,600 rows in window 0, 1,400 in window 1
    stub = Curve.from_pieces([[[400, 0], [400, 300]]])  # dropped, too short
    candidates = [kept, twin, new, stub]
    features = np.array([[c.length] for c in candidates])
    add = BoostedWindowAdd(_cut(), _adder(), 0.5, _NoRowNet(), _FlatMap())
    out = add.add("w1", candidates, np.array([0.9, 0.3, 0.3, 0.3]), features, [0], [kept])
    assert len(out) == 2
    assert out[0] is kept
    assert out[1].y_span == (0.0, 3000.0)
    assert add.add("w1", [kept], np.array([0.9]), features[:1], [0], [kept]) == [kept]


def test_checks_its_model_and_threshold():
    with pytest.raises(ConfigurationError, match="threshold"):
        BoostedWindowAdd(_cut(), _adder(), 1.5, _NoRowNet(), _FlatMap())
    plain = BoostedCurveScorer.train(np.zeros((4, 1)), np.array([[1, 0], [0, 1], [1, 0], [0, 1]], float), ("length",))
    with pytest.raises(ConfigurationError, match="addition features"):
        BoostedWindowAdd(_cut(), plain, 0.5, _NoRowNet(), _FlatMap())
