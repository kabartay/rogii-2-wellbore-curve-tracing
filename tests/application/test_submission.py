import pytest

from wct.adapters.layout import DataLayout
from wct.adapters.parallel import SerialTaskMap
from wct.adapters.results import JsonRunStore
from wct.adapters.submission import CsvZipSubmission
from wct.application.evaluate import TraceJob
from wct.application.submission import check_rows, predict_test, write_submission
from wct.domain.errors import SubmissionError
from wct.domain.limits import SubmissionLimits
from wct.domain.well import TracedWell

from .test_evaluate import Blank, CountingTracer


@pytest.fixture
def submission(tmp_path):
    (tmp_path / "sample_submission.csv").write_text("id,curves\nw1,[]\nw2,[]\n")
    return CsvZipSubmission(DataLayout(tmp_path), tmp_path / "out" / "submission.csv.zip")


def test_predict_then_write_round_trips(tmp_path, submission):
    store = JsonRunStore(tmp_path / "runs")
    job = TraceJob(Blank(), Blank(), CountingTracer(), SubmissionLimits())
    traced = predict_test("r", "t", "blank", submission, job, SerialTaskMap(), store)
    summary = write_submission(traced, submission, SubmissionLimits())
    assert (summary.n_rows, summary.n_curves, summary.n_points, summary.empty_rows) == (2, 2, 4, 0)
    assert submission.read() == [("w1", "[[[0,0],[0,5]]]"), ("w2", "[[[0,0],[0,5]]]")]


def test_write_refuses_untraced_wells(submission):
    with pytest.raises(SubmissionError, match="1 test wells not traced"):
        write_submission({"w1": TracedWell("w1", "[]", 0, 0.0)}, submission, SubmissionLimits())


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("w1", "[]"), ("w1", "[]")], "repeated ids"),
        ([("w1", "[]")], "1 ids missing"),
        ([("w1", "[]"), ("w2", "[]"), ("w3", "[]")], "1 unknown"),
        ([("w1", "[]"), ("w2", "[[[0,0],[0,1]],[[0,0],[0,2]]]")], "well w2: 2 curves"),
    ],
)
def test_check_rows_refuses(rows, message):
    with pytest.raises(SubmissionError, match=message):
        check_rows(rows, ["w1", "w2"], SubmissionLimits(max_curves=1))


def test_long_cells_round_trip(submission):
    cell = "[[" + ",".join(f"[0,{y}]" for y in range(40_000)) + "]]"
    submission.write([("w1", cell), ("w2", "[]")])
    assert submission.read()[0] == ("w1", cell)
