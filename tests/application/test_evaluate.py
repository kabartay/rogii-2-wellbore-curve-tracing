import numpy as np

from wct.adapters.parallel import SerialTaskMap
from wct.adapters.results import JsonRunStore
from wct.application.evaluate import RunSettings, TraceJob, compare, evaluate
from wct.application.ports import Annotations, ImageSource, ProbabilitySource, Scorer
from wct.domain.curves import Curve
from wct.domain.limits import SubmissionLimits
from wct.domain.tracer import Tracer
from wct.domain.well import SolutionRow


class FakeAnnotations(Annotations):
    def well_set(self, name):
        return ["w1", "w2", "w3"]

    def solution(self, well_ids):
        return [SolutionRow(w, "[]", "[[0,0,1,1]]") for w in well_ids]


class Blank(ImageSource, ProbabilitySource):
    @property
    def name(self):
        return "blank"

    def image(self, well_id):
        return np.zeros((2, 2, 3), np.uint8)

    def probability(self, well_id):
        return np.zeros((2, 2), np.uint8)


class CountingTracer(Tracer):
    calls = 0

    def trace(self, prob, image, kind=None):
        CountingTracer.calls += 1
        return [Curve.from_json([[0, 0], [0, 5]])]


class LengthScorer(Scorer):
    def score_per_well(self, solution, predictions):
        return {r.well_id: (None if r.well_id == "w3" else len(predictions[r.well_id]) / 100) for r in solution}


def test_evaluate_resumes_and_scores(tmp_path):
    store = JsonRunStore(tmp_path)
    job = TraceJob(Blank(), Blank(), CountingTracer(), SubmissionLimits())
    settings = RunSettings("t", "blank", "s")
    CountingTracer.calls = 0
    first = evaluate("r", settings, FakeAnnotations(), job, SerialTaskMap(), LengthScorer(), store)
    assert (first.n_wells, first.n_scored, CountingTracer.calls) == (3, 2, 3)
    again = evaluate("r", settings, FakeAnnotations(), job, SerialTaskMap(), LengthScorer(), store)
    assert CountingTracer.calls == 3  # nothing traced twice
    assert again.score == first.score
    assert again.mean_curves == 1.0
    assert compare(store, "r", "r").delta == 0.0
