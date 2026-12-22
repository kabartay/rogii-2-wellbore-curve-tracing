import numpy as np
import pytest

from wct.domain.errors import ConfigurationError
from wct.tracing.baseline import BaselineConfig, BaselineTracer
from wct.tracing.registry import REGISTRY, TracerRegistry
from wct.tracing.skeleton import SkeletonGraph


def test_skeleton_of_a_line_is_one_chain():
    mask = np.zeros((50, 20), bool)
    mask[5:45, 9:12] = True
    graph = SkeletonGraph.from_mask(mask)
    assert graph.n_components == 1
    assert graph.degree.max() <= 2
    assert len(graph.chains()) == 1


def test_skeleton_junction_splits_chains():
    skeleton = np.zeros((21, 21), bool)
    skeleton[0:21, 10] = True  # vertical line
    skeleton[10, 0:10] = True  # branch joining it from the left
    graph = SkeletonGraph.from_skeleton(skeleton)
    assert graph.n_components == 1
    assert graph.degree.max() >= 3
    long_chains = [c for c in graph.chains() if len(c) >= 3]
    assert len(long_chains) == 3


def test_empty_mask_gives_no_curve():
    prob = np.zeros((100, 100), np.uint8)
    assert BaselineTracer().trace(prob, np.zeros((100, 100, 3), np.uint8)) == []


def test_gap_is_linked_and_colours_stay_apart(two_lines):
    mask, image = two_lines
    curves = BaselineTracer().trace(mask.astype(np.uint8) * 255, image)
    assert len(curves) == 2
    xs = sorted(round(float(np.mean(np.concatenate(c.pieces)[:, 0]))) for c in curves)
    assert xs == [60, 220]
    left = next(c for c in curves if np.concatenate(c.pieces)[:, 0].mean() < 100)
    assert len(left.pieces) == 2


def test_different_colours_are_not_linked_across_a_gap(two_lines):
    mask, image = two_lines
    image[1320:2800, 58:64] = (0, 200, 0)  # lower half of the left curve now green
    curves = BaselineTracer().trace(mask.astype(np.uint8) * 255, image)
    assert len(curves) == 3


def test_threshold_applies():
    prob = np.zeros((400, 40), np.uint8)
    prob[10:390, 19:22] = 30  # below 0.15 * 255
    image = np.zeros((400, 40, 3), np.uint8)
    assert BaselineTracer().trace(prob, image) == []
    assert len(BaselineTracer(BaselineConfig(threshold=0.1)).trace(prob, image)) == 1


def test_max_curves_keeps_the_longest():
    prob = np.zeros((1000, 200), np.uint8)
    image = np.full((1000, 200, 3), 255, np.uint8)
    for k, length in enumerate((300, 900, 600)):
        x = 30 + 60 * k
        prob[10 : 10 + length, x : x + 3] = 255
        image[10 : 10 + length, x : x + 3] = (80 * k, 0, 0)
    curves = BaselineTracer(BaselineConfig(max_curves=2)).trace(prob, image)
    assert sorted(round(c.y_span[1] - c.y_span[0], -2) for c in curves) == [600, 900]


def test_config_validation():
    with pytest.raises(ConfigurationError, match="threshold"):
        BaselineConfig(threshold=0.0)


def test_registry():
    keys = REGISTRY.keys()
    assert keys == sorted(set(keys))
    assert {"baseline", "component_paths"} <= set(keys)
    assert isinstance(REGISTRY.create("baseline"), BaselineTracer)
    with pytest.raises(ConfigurationError, match="unknown tracer 'nope'"):
        REGISTRY.create("nope")
    registry = TracerRegistry()
    registry.register("a", BaselineTracer)
    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register("a", BaselineTracer)
