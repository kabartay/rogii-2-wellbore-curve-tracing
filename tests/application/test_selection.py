import numpy as np
import pytest

from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.parallel import SerialTaskMap
from wct.application.ports import CurveScorer, CurveTable, TwinCover, WindowAdd, WindowCut
from wct.application.selection import SelectJob, select_curves, suppress_twins
from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.domain.errors import ConfigurationError
from wct.domain.well import TracedWell
from wct.tracing.curve_features import FEATURE_NAMES


class LengthTable(CurveTable):
    def features(self, well_id, curves):
        return np.array([[c.length] for c in curves])


class LongIsLikely(CurveScorer):
    def chance_paired(self, features):
        return np.clip(features[:, 0] / 1000.0, 0.0, 1.0)


def _well():
    curves = [Curve.from_json([[10, 0], [10, 900]]), Curve.from_json([[50, 0], [50, 100]])]
    return TracedWell("w1", encode_curves(curves), 2, 0.0)


def test_select_keeps_curves_at_or_above_the_threshold():
    kept = select_curves({"w1": _well()}, SelectJob(LengthTable(), LongIsLikely(), 0.5), SerialTaskMap())
    curves = parse_curves(kept["w1"].curves, "w1")
    assert kept["w1"].n_curves == 1
    assert curves[0].length == pytest.approx(900)


def test_threshold_out_of_range():
    with pytest.raises(ConfigurationError):
        SelectJob(LengthTable(), LongIsLikely(), 1.5)


def test_scorer_refuses_other_features():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, len(FEATURE_NAMES)))
    windows = np.column_stack([(x[:, 0] > 0) * 2.0, (x[:, 0] <= 0) * 2.0])
    scorer = BoostedCurveScorer.train(x, windows)
    assert scorer.chance_paired(x[:2]).shape == (2,)
    with pytest.raises(ConfigurationError):
        BoostedCurveScorer(scorer.model, ("length",))


def test_suppress_twins_keeps_the_likelier_twin_only():
    chance = np.array([0.6, 0.9, 0.5, 0.2])
    cover = np.zeros((4, 4))
    cover[0, 1] = cover[1, 0] = 0.8  # 0 and 1 are twins; 1 is likelier
    cover[2, 1] = 0.3  # 2 lies along 1 only a little
    assert suppress_twins(chance, cover, 0.3, 0.5) == [1, 2]
    assert suppress_twins(chance, cover, 0.3, 0.25) == [1]
    assert suppress_twins(chance, cover, 0.3, 1.0) == [0, 1, 2]
    assert suppress_twins(chance, None, 0.55, 0.5) == [0, 1]
    assert suppress_twins(np.zeros(0), np.zeros((0, 0)), 0.3, 0.5) == []


class _AllTwins(TwinCover):
    def cover(self, well_id, curves):
        return 1.0 - np.eye(len(curves))


def test_select_job_suppresses_twins_and_checks_its_settings():
    job = SelectJob(LengthTable(), LongIsLikely(), 0.05, _AllTwins(), 0.5)
    kept = select_curves({"w1": _well()}, job, SerialTaskMap())
    assert kept["w1"].n_curves == 1
    with pytest.raises(ConfigurationError, match="union"):
        SelectJob(LengthTable(), LongIsLikely(), 0.3, None, 0.5)
    with pytest.raises(ConfigurationError, match="overlap"):
        SelectJob(LengthTable(), LongIsLikely(), 0.3, _AllTwins(), 0.0)


def test_suppress_twins_takes_a_threshold_per_curve():
    chance = np.array([0.6, 0.9, 0.5, 0.25])
    cover = np.zeros((4, 4))
    cover[0, 1] = cover[1, 0] = 0.8
    assert suppress_twins(chance, cover, np.array([0.3, 0.95, 0.3, 0.2]), 0.5) == [0, 2, 3]
    assert suppress_twins(chance, cover, np.full(4, 0.3), 0.5) == suppress_twins(chance, cover, 0.3, 0.5)


class SourceTable(CurveTable):
    """Length, then 1 for the first curve (RowNet) and 0 for the others (masks)."""

    def features(self, well_id, curves):
        return np.array([[c.length, float(i == 0)] for i, c in enumerate(curves)])


def test_select_job_keeps_by_source_threshold():
    # Chances 0.9 (RowNet) and 0.1 (mask): a low mask threshold keeps both, a high RowNet one keeps only the mask.
    both = SelectJob(SourceTable(), LongIsLikely(), 0.5, mask_threshold=0.05, source_column=1)
    assert select_curves({"w1": _well()}, both, SerialTaskMap())["w1"].n_curves == 2
    mask_only = SelectJob(SourceTable(), LongIsLikely(), 0.95, mask_threshold=0.05, source_column=1)
    kept = select_curves({"w1": _well()}, mask_only, SerialTaskMap())["w1"]
    assert parse_curves(kept.curves, "w1")[0].length == pytest.approx(100)
    with pytest.raises(ConfigurationError, match="source column"):
        SelectJob(SourceTable(), LongIsLikely(), 0.3, mask_threshold=0.2)
    with pytest.raises(ConfigurationError, match="mask threshold"):
        SelectJob(SourceTable(), LongIsLikely(), 0.3, mask_threshold=1.2, source_column=1)


class _KeepTopWindow(WindowCut):
    """Cuts every curve down to its rows above 1,600 (window 0) and records what it was given."""

    def __init__(self):
        self.seen = None

    def cut(self, curves, chances, features):
        self.seen = (len(curves), chances.tolist(), features.shape)
        return [c for c in (c.within_windows({0}, 1600) for c in curves) if c is not None]


def test_select_job_hands_the_kept_curves_to_the_window_cut():
    cut = _KeepTopWindow()
    curves = [Curve.from_json([[10, 0], [10, 3000]]), Curve.from_json([[50, 2000], [50, 2100]])]
    well = TracedWell("w1", encode_curves(curves), 2, 0.0)
    job = SelectJob(LengthTable(), LongIsLikely(), 0.05, window_cut=cut)
    kept = select_curves({"w1": well}, job, SerialTaskMap())["w1"]
    assert cut.seen == (2, [1.0, 0.1], (2, 1))
    assert kept.n_curves == 1
    assert parse_curves(kept.curves, "w1")[0].y_span == (0.0, 1600.0)


class _AddEverything(WindowAdd):
    """Appends every dropped candidate whole and records what it was given."""

    def __init__(self):
        self.seen = None

    def add(self, well_id, candidates, chances, features, kept, output):
        self.seen = (well_id, len(candidates), kept, len(output))
        return output + [c for i, c in enumerate(candidates) if i not in kept]


def test_select_job_hands_candidates_and_cut_output_to_the_window_add():
    add = _AddEverything()
    curves = [Curve.from_json([[10, 0], [10, 3000]]), Curve.from_json([[50, 2000], [50, 2100]])]
    well = TracedWell("w1", encode_curves(curves), 2, 0.0)
    job = SelectJob(LengthTable(), LongIsLikely(), 0.5, window_cut=_KeepTopWindow(), window_add=add)
    kept = select_curves({"w1": well}, job, SerialTaskMap())["w1"]
    assert add.seen == ("w1", 2, [0], 1)
    spans = [c.y_span for c in parse_curves(kept.curves, "w1")]
    assert spans == [(0.0, 1600.0), (2000.0, 2100.0)]
    with pytest.raises(ConfigurationError, match="window cut"):
        SelectJob(LengthTable(), LongIsLikely(), 0.5, window_add=add)
