import numpy as np
import pytest

from wct.domain.curves import Curve
from wct.domain.errors import AnnotationError, ConfigurationError, SubmissionError
from wct.domain.limits import SubmissionLimits
from wct.domain.stats import kind_weights, paired_bootstrap
from wct.domain.zone import Zone


def test_zone_bounds_are_inclusive():
    zone = Zone.parse("[[0, 0, 10, 10], [20, 0, 30, 5]]", "w")
    xy = np.array([[0.0, 0.0], [10.0, 10.0], [10.5, 5.0], [25.0, 5.0], [25.0, 6.0]])
    assert zone.contains(xy).tolist() == [True, True, False, True, False]
    assert zone.y_range == (0.0, 10.0)


@pytest.mark.parametrize("cell", ["[]", "[[1, 2, 3]]", "nope"])
def test_bad_zone(cell):
    with pytest.raises(AnnotationError, match="w: zone"):
        Zone.parse(cell, "w")


def _vertical(length):
    return Curve.from_json([[0, 0], [0, length]])


def test_fit_keeps_the_longest_curves_in_order():
    curves = [_vertical(n) for n in (5, 50, 1, 30)]
    kept = SubmissionLimits(max_curves=2).fit(curves, "w")
    assert [c.length for c in kept] == [50, 30]


def test_fit_refuses_too_many_points():
    with pytest.raises(SubmissionError, match="well w: 6 points"):
        SubmissionLimits(max_points=5).fit([_vertical(1), _vertical(2), _vertical(3)], "w")


def test_fit_refuses_a_too_long_piece():
    with pytest.raises(SubmissionError, match="curve 0: a piece is longer"):
        SubmissionLimits(max_piece_length=10).fit([_vertical(11)], "w")


def test_paired_bootstrap():
    a = {"w1": 0.9, "w2": 0.8, "w3": 0.7, "only_a": 0.0}
    b = {"w1": 0.5, "w2": 0.6, "w3": 0.6}
    c = paired_bootstrap(a, b)
    assert c.n == 3
    assert c.delta == pytest.approx(0.2333333)
    assert c.a_better
    assert (c.wins, c.losses) == (3, 0)


def test_paired_bootstrap_needs_common_wells():
    with pytest.raises(ConfigurationError, match="share no scored well"):
        paired_bootstrap({"a": 1.0}, {"b": 1.0})


def test_kind_weights_give_the_target_mix():
    kinds = {"a": "rgb", "b": "rgb", "c": "rgb", "d": "palette"}
    w = kind_weights(kinds, ["rgb", "palette", "palette", "grey"])  # grey is not in the validation set
    assert w["a"] == pytest.approx((1 / 3) / (3 / 4))
    assert w["d"] == pytest.approx((2 / 3) / (1 / 4))
    assert sum(w.values()) / len(w) == pytest.approx(1.0)


def test_weighted_bootstrap_uses_the_weights():
    a, b = {"x": 1.0, "y": 0.0}, {"x": 0.0, "y": 0.0}
    c = paired_bootstrap(a, b, weights={"x": 3.0, "y": 1.0})
    assert c.delta == pytest.approx(0.75)
    assert c.mean_a == pytest.approx(0.75)
