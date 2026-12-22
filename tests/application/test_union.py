"""Union of two traced runs (wct.application.union)."""

from __future__ import annotations

import pytest

from wct.application.union import union_wells
from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.domain.errors import ConfigurationError
from wct.domain.well import TracedWell


def _well(well_id: str, xs: list[float], seconds: float = 1.0) -> TracedWell:
    curves = [Curve.from_json([[x, 0], [x, 100]]) for x in xs]
    return TracedWell(well_id, encode_curves(curves), len(curves), seconds)


def test_first_runs_curves_then_the_seconds() -> None:
    joined = union_wells({"a": _well("a", [1, 2]), "b": _well("b", [])}, {"b": _well("b", [9]), "a": _well("a", [3])})
    assert list(joined) == ["a", "b"]
    assert [c.pieces[0][0, 0] for c in parse_curves(joined["a"].curves, "a")] == [1, 2, 3]
    assert (joined["a"].n_curves, joined["b"].n_curves, joined["a"].seconds) == (3, 1, 2.0)


def test_runs_over_other_wells_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="c"):
        union_wells({"a": _well("a", [1])}, {"a": _well("a", [1]), "c": _well("c", [1])})


def test_the_longest_curves_are_kept_up_to_the_cap() -> None:
    short = Curve.from_json([[1, 0], [1, 10]])
    long = Curve.from_json([[2, 0], [2, 500]])
    first = {"a": TracedWell("a", encode_curves([short, long]), 2, 0.0)}
    second = {"a": TracedWell("a", encode_curves([long, short]), 2, 0.0)}
    kept = parse_curves(union_wells(first, second, max_curves=2)["a"].curves, "a")
    assert [c.length for c in kept] == [500.0, 500.0]


def test_three_runs_join_in_order() -> None:
    joined = union_wells({"a": _well("a", [1])}, {"a": _well("a", [2])}, {"a": _well("a", [3, 4])})
    assert [c.pieces[0][0, 0] for c in parse_curves(joined["a"].curves, "a")] == [1, 2, 3, 4]
    assert (joined["a"].n_curves, joined["a"].seconds) == (4, 3.0)


def test_one_run_alone_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="two runs"):
        union_wells({"a": _well("a", [1])})
