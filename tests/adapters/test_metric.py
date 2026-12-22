"""The official metric through its adapter (needs data/raw/metric.py; the native test needs the built kernel)."""

from pathlib import Path

import pytest

from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.domain.errors import MetricError
from wct.domain.well import SolutionRow

REPO = Path(__file__).resolve().parents[2]
METRIC = REPO / "data/raw/metric.py"
NATIVE = REPO / "build/native" / LIBRARY_NAME

pytestmark = pytest.mark.skipif(not METRIC.exists(), reason="metric.py not downloaded")

GT = "[[[100,0],[100,3000]],[[300,0],[300,3000]]]"
ZONE = "[[0,0,500,3000]]"


@pytest.fixture(scope="module")
def metric():
    return OfficialMetric(METRIC, NATIVE, n_jobs=1)


def test_perfect_half_and_missing(metric):
    rows = [SolutionRow("a", GT, ZONE), SolutionRow("b", GT, ZONE), SolutionRow("c", GT, ZONE)]
    scores = metric.score_per_well(rows, {"a": GT, "b": "[[[100,0],[100,3000]]]"})
    assert scores["a"] == pytest.approx(1.0)
    assert scores["b"] == pytest.approx(1 / 1.5)  # one pair with F = 1, one missed: 1 / (1 + 0.5)
    assert scores["c"] == 0.0


def test_rejection_is_a_metric_error(metric):
    too_many = "[" + ",".join(["[[0,0],[0,100]]"] * 301) + "]"
    with pytest.raises(MetricError, match="more than 300 curves"):
        metric.score_per_well([SolutionRow("a", GT, ZONE)], {"a": too_many})


@pytest.mark.skipif(not NATIVE.exists(), reason="native metric not built")
def test_native_kernel_loads(metric):
    assert metric.native
