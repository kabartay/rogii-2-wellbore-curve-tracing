import numpy as np
import pytest

from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.window_cut import BoostedWindowCut
from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.tracing.window_features import WINDOW_FEATURE_NAMES, window_parts


def _scorer_paired_when_long_in_window():
    """A part model that calls a part paired when it covers more than 1,000 rows of its window."""
    rng = np.random.default_rng(0)
    n = 400
    x = np.zeros((n, 1 + len(WINDOW_FEATURE_NAMES)))
    x[:, 1] = rng.uniform(0, 1600, n)  # win_rows
    paired = x[:, 1] > 1000
    windows = np.column_stack([paired, ~paired]).astype(float)
    return BoostedCurveScorer.train(x, windows, ("length", *WINDOW_FEATURE_NAMES))


def test_boosted_window_cut_drops_short_window_parts():
    cut = BoostedWindowCut(_scorer_paired_when_long_in_window(), 0.5)
    curve = Curve.from_pieces([[[10, 0], [10, 2000]]])  # 1,600 rows in window 0, 400 in window 1
    kept = cut.cut([curve], np.array([0.9]), np.array([[2000.0]]))
    assert len(kept) == 1
    assert kept[0].y_span == (0.0, 1600.0)
    assert cut.cut([], np.zeros(0), np.zeros((0, 1))) == []


def test_boosted_window_cut_checks_its_model_and_threshold():
    with pytest.raises(ConfigurationError, match="threshold"):
        BoostedWindowCut(_scorer_paired_when_long_in_window(), 1.5)
    plain = BoostedCurveScorer.train(np.zeros((4, 1)), np.array([[1, 0], [0, 1], [1, 0], [0, 1]], float), ("length",))
    with pytest.raises(ConfigurationError, match="window features"):
        BoostedWindowCut(plain, 0.5)


def test_window_parts_feed_the_model_in_its_column_order():
    curve = Curve.from_pieces([[[10, 0], [10, 2000]]])
    parts = window_parts([curve], np.array([0.9]), 1600)
    assert parts.features.shape[1] == len(WINDOW_FEATURE_NAMES)
