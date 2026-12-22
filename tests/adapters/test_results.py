import pytest

from wct.adapters.results import JsonRunStore
from wct.domain.errors import ResultStoreError, RunConflictError
from wct.domain.well import TracedWell


def test_resume_and_conflict(tmp_path):
    store = JsonRunStore(tmp_path)
    store.open("r", {"tracer": "baseline"})
    store.add_traced("r", TracedWell("w1", "[]", 0, 0.5))
    store.open("r", {"tracer": "baseline"})
    assert list(store.traced("r")) == ["w1"]
    with pytest.raises(RunConflictError, match="run r was made with"):
        store.open("r", {"tracer": "other"})


def test_torn_last_line_is_ignored_but_not_earlier_ones(tmp_path):
    store = JsonRunStore(tmp_path)
    store.open("r", {})
    store.add_traced("r", TracedWell("w1", "[]", 0, 0.1))
    path = tmp_path / "r" / "traced.jsonl"
    path.write_text(path.read_text() + '{"well_id": "w2", "cur')
    assert list(store.traced("r")) == ["w1"]
    path.write_text('{"broken\n' + path.read_text())
    with pytest.raises(ResultStoreError, match=r"line 1 is corrupt"):
        store.traced("r")


def test_scores_round_trip_and_missing(tmp_path):
    store = JsonRunStore(tmp_path)
    store.open("r", {})
    with pytest.raises(ResultStoreError, match=r"scores\.json not found"):
        store.scores("r")
    store.save_scores("r", {"a": 0.5, "b": None})
    assert store.scores("r") == {"a": 0.5, "b": None}
