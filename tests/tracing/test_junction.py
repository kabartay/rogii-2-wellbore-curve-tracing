import itertools

import numpy as np
import pytest
from skimage.draw import line

from wct.domain.errors import ConfigurationError
from wct.tracing.baseline import BaselineTracer
from wct.tracing.junction import JunctionConfig, JunctionTracer
from wct.tracing.linking import Fragments, GapLinker
from wct.tracing.skeleton import SkeletonGraph


def _thick_line(mask, image, x0, y0, x1, y1, colour):
    rr, cc = line(y0, x0, y1, x1)
    for dx in (-1, 0, 1):
        mask[rr, np.clip(cc + dx, 0, mask.shape[1] - 1)] = True
        image[rr, np.clip(cc + dx, 0, mask.shape[1] - 1)] = colour


@pytest.fixture
def crossing():
    """Two straight curves of the same colour crossing in an X."""
    h, w = 2000, 400
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    _thick_line(mask, image, 100, 0, 300, 1999, (0, 0, 0))
    _thick_line(mask, image, 300, 0, 100, 1999, (0, 0, 0))
    return mask, image


def test_ordered_chain_walks_the_path():
    skeleton = np.zeros((30, 30), bool)
    rr, cc = line(2, 25, 27, 3)  # a diagonal running right to left as it goes down
    skeleton[rr, cc] = True
    graph = SkeletonGraph.from_skeleton(skeleton)
    (path,) = graph.ordered_chains()
    steps = np.abs(np.diff(graph.xs[path])) + np.abs(np.diff(graph.ys[path]))
    assert len(path) == len(rr)
    assert steps.max() <= 2  # consecutive pixels are neighbours, not a raster jump


@pytest.mark.parametrize("crossings_only", [False, True])
def test_crossing_curves_are_separated(crossing, crossings_only):
    mask, image = crossing
    prob = mask.astype(np.uint8) * 255
    assert len(BaselineTracer().trace(prob, image)) == 1
    curves = JunctionTracer(JunctionConfig(crossings_only=crossings_only)).trace(prob, image)
    assert len(curves) == 2
    for c in curves:
        pts = np.concatenate(c.pieces)
        top, bottom = pts[np.argmin(pts[:, 1])], pts[np.argmax(pts[:, 1])]
        assert abs(top[0] - bottom[0]) > 150  # each curve keeps going straight through the crossing


def test_gap_and_colour_rules_still_apply():
    h, w = 3000, 300
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    mask[100:1200, 59:62] = True
    image[100:1200, 59:62] = (200, 0, 0)
    mask[1320:2800, 60:63] = True
    image[1320:2800, 60:63] = (200, 0, 0)
    mask[50:2900, 219:222] = True
    image[50:2900, 219:222] = (0, 0, 200)
    curves = JunctionTracer().trace(mask.astype(np.uint8) * 255, image)
    assert sorted(len(c.pieces) for c in curves) == [1, 2]


def test_gap_linker_orders_tracks_top_down():
    frags = Fragments(
        top_x=np.array([10.0, 10.0, 10.0]),
        top_y=np.array([2000.0, 0.0, 1000.0]),
        bottom_x=np.array([10.0, 10.0, 10.0]),
        bottom_y=np.array([2900.0, 900.0, 1900.0]),
        colour=np.zeros((3, 3)),
    )
    assert GapLinker().link(frags) == [[1, 2, 0]]


def test_config_validation():
    with pytest.raises(ConfigurationError, match="max_turn_deg"):
        JunctionConfig(max_turn_deg=100.0, two_end_turn_deg=90.0)


def test_crossings_only_keeps_a_sharp_spike_in_one_curve():
    """A zigzag whose spike tip touches itself makes junctions; it must stay one curve."""
    h, w = 1200, 300
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    pts = [(100, 0), (100, 400), (260, 430), (102, 460), (100, 1199)]  # a spike returning onto the line
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        _thick_line(mask, image, x0, y0, x1, y1, (0, 0, 0))
    curves = JunctionTracer(JunctionConfig(crossings_only=True)).trace(mask.astype(np.uint8) * 255, image)
    assert len(curves) == 1


def test_agglomerate_by_colour():
    from wct.tracing.colour import agglomerate_by_colour

    sizes = np.array([500, 10, 500, 500])
    colours = np.array([[0, 0, 0], [250, 0, 0], [5, 5, 5], [200, 0, 0]], float)
    edges = [(0, 1), (1, 2), (2, 3)]
    labels = agglomerate_by_colour(sizes, colours, edges, max_distance=60, min_size=30)
    assert labels[0] == labels[1] == labels[2]  # the tiny red piece follows its neighbours
    assert labels[3] != labels[2]  # the long red curve stays apart from the black one


def test_filtered_tracer_drops_short_and_faint_curves():
    from wct.domain.curves import Curve
    from wct.domain.tracer import Tracer
    from wct.tracing.filters import CurveFilterConfig, FilteredTracer, curve_mean_probability

    prob = np.zeros((100, 20), np.uint8)
    prob[:, 5] = 250
    prob[:, 15] = 100
    strong, faint, short = (Curve.from_json([[5, 0], [5, 99]]), Curve.from_json([[15, 0], [15, 99]]),
                            Curve.from_json([[5, 0], [5, 9]]))  # fmt: skip
    assert curve_mean_probability(strong, prob) == 250
    assert curve_mean_probability(Curve.from_json([[5, 0], [5, 49], None, [15, 50], [15, 99]]), prob) == (
        pytest.approx(175, abs=10)
    )

    class Fixed(Tracer):
        def trace(self, prob, image, kind=None):
            return [strong, faint, short]

    kept = FilteredTracer(Fixed(), CurveFilterConfig(min_length=50, min_mean_prob=200)).trace(prob, None)
    assert kept == [strong]
    with pytest.raises(ConfigurationError, match="curve filter"):
        CurveFilterConfig(min_mean_prob=300)


def test_line_style_separates_same_colour_curves():
    """A solid and a dashed black curve touching in a Y stay apart only with the style coordinate."""
    from wct.tracing.colour import ink_coverage

    h, w = 3000, 300
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    _thick_line(mask, image, 100, 0, 100, 2999, (0, 0, 0))  # solid
    _thick_line(mask, image, 200, 0, 103, 1500, (0, 0, 0))  # dashed, joins the solid one at mid height
    rr, cc = line(0, 200, 1500, 103)
    gaps = (rr // 12) % 2 == 1
    for dx in (-1, 0, 1):
        image[rr[gaps], np.clip(cc[gaps] + dx, 0, w - 1)] = 255
    ys, xs = np.nonzero(mask[:1400, 150:])
    assert ink_coverage(image, ys, xs + 150, np.zeros(3)) < 0.8
    prob = mask.astype(np.uint8) * 255
    base = JunctionConfig(
        crossings_only=True, join_pieces=True, colour_join_max=100, colour_min_px=200, ink_colour=True,
        colour_agglomerative=True, crossing_margin_deg=float("inf"),
    )  # fmt: skip
    assert len(JunctionTracer(base).trace(prob, image)) == 1
    import dataclasses

    assert len(JunctionTracer(dataclasses.replace(base, style_weight=300)).trace(prob, image)) == 2


def test_shared_bridges_only_where_the_group_has_no_chain_of_its_own():
    # chains: 0 (A, free end -> cluster 10), 1 (A, cluster 10 -> 20), 2 (A, cluster 20 -> free end),
    # 3 (B, free end -> 10), 4 (B, 20 -> free end), 5 (C, 10 -> 20, a second curve with its own chain).
    ends = [[-1, 10], [10, 20], [20, -1], [-1, 10], [20, -1], [10, 20]]
    group = {0: 0, 1: 0, 2: 0, 3: 3, 4: 3, 5: 5}
    groups = {0: [0, 1, 2], 3: [3, 4], 5: [5]}
    extra = JunctionTracer._shared_bridges(ends, groups, group.__getitem__)
    assert sorted(extra[3]) == [1, 5]  # B touches 10 and 20 without a chain between them
    assert 0 not in extra  # A has its own chain between 10 and 20


def test_shared_stroke_splits_two_same_colour_curves():
    """Two black curves run on one stroke between y 1000 and 2000 and part at both ends."""
    h, w = 3000, 300
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    _thick_line(mask, image, 100, 0, 100, 2999, (0, 0, 0))
    for (x0, y0), (x1, y1) in itertools.pairwise([(220, 0), (100, 1000), (100, 2000), (220, 2999)]):
        _thick_line(mask, image, x0, y0, x1, y1, (0, 0, 0))
    prob = mask.astype(np.uint8) * 255
    base = JunctionConfig(
        crossings_only=True, join_pieces=True, colour_join_max=100, colour_min_px=200, ink_colour=True,
        colour_agglomerative=True, crossing_margin_deg=float("inf"),
    )  # fmt: skip
    assert len(JunctionTracer(base).trace(prob, image)) == 1
    import dataclasses

    curves = JunctionTracer(dataclasses.replace(base, split_shared_strokes=True)).trace(prob, image)
    assert len(curves) == 2
    for c in curves:
        pts = np.concatenate(c.pieces)
        assert pts[:, 1].max() - pts[:, 1].min() > 2500  # each runs the full height, through the shared stroke
