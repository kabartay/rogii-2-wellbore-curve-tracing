"""Union of two traced runs, well by well (IDEAS R4, OpenSpec ``row-union``)."""

from __future__ import annotations

from collections.abc import Mapping

from wct.domain.curves import encode_curves, parse_curves
from wct.domain.errors import ConfigurationError
from wct.domain.limits import SubmissionLimits
from wct.domain.well import TracedWell


def union_wells(
    first: Mapping[str, TracedWell], *others: Mapping[str, TracedWell], max_curves: int = SubmissionLimits.max_curves
) -> dict[str, TracedWell]:
    """Per well, the curves of ``first`` followed by those of each other run in order, at most ``max_curves``.

    Where the runs together hold more than ``max_curves`` curves (the metric's per-well cap), the longest are kept in
    their order, as each run's own tracer did (``SubmissionLimits.fit``).

    Args:
        first: Traced wells of the first run (the RowNet decoding).
        *others: Traced wells of the other runs (more RowNet decodings, then the mask run); each must hold the same
            wells.
        max_curves: Most curves kept per well.

    Returns:
        The joined wells by id, in ``first``'s order; ``seconds`` is the sum of all runs'.

    Raises:
        ConfigurationError: If a well is not in every run, or no other run is given.
    """
    if not others:
        raise ConfigurationError("a union needs at least two runs")
    for other in others:
        only = sorted(set(first) ^ set(other))
        if only:
            raise ConfigurationError(f"the runs to join hold different wells, e.g. {only[0]} ({len(only)} in one only)")
    out: dict[str, TracedWell] = {}
    for well_id, a in first.items():
        curves = parse_curves(a.curves, well_id)
        seconds = a.seconds
        for other in others:
            curves += parse_curves(other[well_id].curves, well_id)
            seconds += other[well_id].seconds
        if len(curves) > max_curves:
            longest = set(sorted(range(len(curves)), key=lambda i: -curves[i].length)[:max_curves])
            curves = [c for i, c in enumerate(curves) if i in longest]
        out[well_id] = TracedWell(well_id, encode_curves(curves), len(curves), seconds)
    return out
