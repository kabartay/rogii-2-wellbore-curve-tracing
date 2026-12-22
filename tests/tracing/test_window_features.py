import numpy as np
import pytest

from wct.domain.curves import Curve
from wct.tracing.window_features import (
    DENSITY_FEATURE_NAMES,
    EVIDENCE_FEATURE_NAMES,
    RIVAL_FEATURE_NAMES,
    STACK_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    OutputPart,
    density_features,
    evidence_features,
    rival_features,
    stack_features,
    window_parts,
)


def test_window_parts_cover_every_reached_window_with_context():
    long = Curve.from_pieces([[[10, 0], [10, 4000]]])  # windows 0, 1, 2
    short = Curve.from_pieces([[[30, 1700], [30, 2000]]])  # window 1 only
    parts = window_parts([long, short], np.array([0.9, 0.4]), 1600)
    assert parts.features.shape == (4, len(WINDOW_FEATURE_NAMES))
    assert parts.curve.tolist() == [0, 0, 0, 1]
    assert parts.window.tolist() == [0, 1, 2, 1]
    col = {n: i for i, n in enumerate(WINDOW_FEATURE_NAMES)}
    f = parts.features
    np.testing.assert_allclose(f[:, col["win_rows"]], [1600, 1600, 800, 300])
    np.testing.assert_allclose(f[:, col["win_n_kept"]], [1, 2, 1, 2])
    np.testing.assert_allclose(f[:, col["win_chance_rank"]], [1.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(f[:, col["win_nearest_dx"]], [1600, 20, 1600, 20])
    np.testing.assert_allclose(f[:, col["win_chance_max_other"]], [0.0, 0.4, 0.0, 0.9])
    np.testing.assert_allclose(f[:, col["win_edge"]], [1, 0, 1, 0])


def test_window_parts_of_no_curve():
    parts = window_parts([], np.zeros(0), 1600)
    assert parts.features.shape == (0, len(WINDOW_FEATURE_NAMES))


def _parts():
    long = Curve.from_pieces([[[10, 0], [10, 4000]]])  # windows 0, 1, 2
    short = Curve.from_pieces([[[30, 1700], [30, 2000]]])  # window 1 only
    return [long, short], window_parts([long, short], np.array([0.9, 0.4]), 1600)


def test_evidence_reads_the_map_and_presence_inside_the_window():
    curves, parts = _parts()
    prob = np.zeros((4100, 64), np.uint8)
    prob[:, 10] = 200  # the long curve's column
    prob[1600:, 10] = 100
    ry = np.arange(0.0, 4001.0, 4.0)
    rp = np.where(ry < 1600, 0.9, 0.5)
    rows = [(ry, rp), None]  # long: a RowNet curve; short: a mask curve
    f = evidence_features(curves, parts, 1600, prob, rows)
    col = {n: i for i, n in enumerate(EVIDENCE_FEATURE_NAMES)}
    assert f.shape == (4, len(EVIDENCE_FEATURE_NAMES))
    assert f[0, col["win_prob_mean"]] > 199
    assert abs(f[2, col["win_prob_mean"]] - 100) < 1e-9
    assert f[3, col["win_prob_mean"]] == 0
    np.testing.assert_allclose(f[[0, 2], col["win_row_presence"]], [0.9, 0.5], atol=0.01)
    np.testing.assert_allclose(f[[0, 1, 2], col["win_row_fill"]], 1.0, atol=0.01)
    assert np.isnan(f[3, col["win_row_presence"]])
    assert np.isnan(f[3, col["win_row_fill"]])


def test_density_counts_candidates_and_near_rivals():
    curves, parts = _parts()
    twin = Curve.from_pieces([[[14, 1600], [14, 3000]]])  # near the long curve in windows 1
    far = Curve.from_pieces([[[300, 0], [300, 1000]]])  # window 0 only, far away
    candidates = [curves[0], twin, curves[1], far]
    chances = np.array([0.9, 0.3, 0.4, 0.1])
    f = density_features(curves, parts, 1600, candidates, chances, [0, 2])
    col = {n: i for i, n in enumerate(DENSITY_FEATURE_NAMES)}
    np.testing.assert_allclose(f[:, col["win_cand_n"]], [2, 3, 1, 3])
    np.testing.assert_allclose(f[:, col["win_cand_chance_sum"]], [1.0, 1.6, 0.9, 1.6])
    np.testing.assert_allclose(f[:, col["win_cand_near_n"]], [0, 1, 0, 1])  # short (x 30) is 16 px from the twin
    np.testing.assert_allclose(f[:, col["win_cand_near_max"]], [0.0, 0.3, 0.0, 0.3])
    with pytest.raises(ValueError, match="kept indices"):
        density_features(curves, parts, 1600, candidates, chances, [0])


def test_stack_gives_neighbouring_and_curve_chances():
    _, parts = _parts()
    f = stack_features(parts, np.array([0.2, 0.6, 0.7, 0.5]))
    col = {n: i for i, n in enumerate(STACK_FEATURE_NAMES)}
    np.testing.assert_allclose(f[:, col["win_prev_chance"]], [np.nan, 0.2, 0.6, np.nan])
    np.testing.assert_allclose(f[:, col["win_next_chance"]], [0.6, 0.7, np.nan, np.nan])
    np.testing.assert_allclose(f[:, col["win_curve_min"]], [0.2, 0.2, 0.2, 0.5])
    np.testing.assert_allclose(f[:, col["win_curve_mean"]], [0.5, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(f[:, col["win_curve_parts"]], [3, 3, 3, 1])


def test_rival_features_measure_the_output_in_the_window():
    curves, parts = _parts()  # long (x 10) in windows 0-2, short (x 30) in window 1
    kept = Curve.from_pieces([[[12, 1600], [12, 3200]]])
    output = [OutputPart(1, kept, 0.8), OutputPart(1, Curve.from_pieces([[[200, 1600], [200, 3200]]]), 0.6)]
    f = rival_features(curves, parts, 1600, output)
    col = {n: i for i, n in enumerate(RIVAL_FEATURE_NAMES)}
    np.testing.assert_allclose(f[:, col["rival_n"]], [0, 2, 0, 2])
    np.testing.assert_allclose(f[:, col["rival_chance_sum"]], [0, 1.4, 0, 1.4])
    np.testing.assert_allclose(f[:, col["rival_near_dx"]], [1600, 2, 1600, 18])
    np.testing.assert_allclose(f[:, col["rival_near_chance"]], [0, 0.8, 0, 0.8])
    np.testing.assert_allclose(f[:, col["rival_cover"]], [0, 1, 0, 0])
