"""Test predictions and the submission file: trace the test wells, then write and re-check the rows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

from wct.application.evaluate import RunSettings, TraceJob, trace_wells
from wct.application.ports import RunStore, SubmissionFile, TaskMap
from wct.domain.curves import parse_curves
from wct.domain.errors import SubmissionError
from wct.domain.limits import SubmissionLimits
from wct.domain.well import TracedWell

TEST_SET = "test"


@dataclass(frozen=True)
class SubmissionSummary:
    """What was written.

    Attributes:
        n_rows: Rows in the file (one per sample id).
        n_curves: Curves over all rows.
        n_points: Points over all rows.
        empty_rows: Rows with no curve.
    """

    n_rows: int
    n_curves: int
    n_points: int
    empty_rows: int


def predict_test(
    run: str,
    tracer: str,
    source: str,
    submission: SubmissionFile,
    job: TraceJob,
    tasks: TaskMap,
    store: RunStore,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, TracedWell]:
    """Traces every test well (the ids of the sample submission), resuming a stopped run.

    Args:
        run: Run name (directory under ``runs/``).
        tracer: Tracer registry key (recorded in the run settings).
        source: Probability source name (recorded in the run settings).
        submission: Gives the test ids.
        job: Traces one well.
        tasks: Runs ``job`` over wells.
        store: Run storage.
        progress: Called with (done, total) after every traced well.

    Returns:
        The traced test wells.
    """
    settings = RunSettings(tracer=tracer, source=source, well_set=TEST_SET)
    return trace_wells(run, {**asdict(settings), "limit": None}, submission.sample_ids(), job, tasks, store, progress)


def check_rows(rows: list[tuple[str, str]], sample_ids: list[str], limits: SubmissionLimits) -> SubmissionSummary:
    """Checks submission rows the way the competition does before scoring.

    Args:
        rows: ``(id, curves JSON)`` rows.
        sample_ids: Ids that must each appear exactly once.
        limits: Per-well limits.

    Returns:
        Counts over the rows.

    Raises:
        SubmissionError: If an id is missing, repeated or unknown, a cell does not parse, or a well breaks a limit.
    """
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise SubmissionError(f"repeated ids: {sorted({i for i in ids if ids.count(i) > 1})[:5]}")
    missing = sorted(set(sample_ids) - set(ids))
    unknown = sorted(set(ids) - set(sample_ids))
    if missing or unknown:
        raise SubmissionError(
            f"{len(missing)} ids missing (e.g. {missing[:3]}), {len(unknown)} unknown ({unknown[:3]})"
        )
    n_curves = n_points = empty = 0
    for well_id, cell in rows:
        curves = parse_curves(cell, well_id)
        if len(curves) > limits.max_curves:
            raise SubmissionError(f"well {well_id}: {len(curves)} curves, the limit is {limits.max_curves}")
        limits.fit(curves, well_id)
        n_curves += len(curves)
        n_points += sum(c.n_points for c in curves)
        empty += not curves
    return SubmissionSummary(len(rows), n_curves, n_points, empty)


def write_submission(
    traced: Mapping[str, TracedWell], submission: SubmissionFile, limits: SubmissionLimits
) -> SubmissionSummary:
    """Writes one row per sample id from the traced wells, then reads the file back and checks it.

    Args:
        traced: Traced test wells; every sample id must be among them.
        submission: The file to write.
        limits: Per-well limits.

    Returns:
        Counts over the written file.

    Raises:
        SubmissionError: If a sample id was not traced, or the written file fails the checks.
    """
    sample_ids = submission.sample_ids()
    untraced = [w for w in sample_ids if w not in traced]
    if untraced:
        raise SubmissionError(f"{len(untraced)} test wells not traced (e.g. {untraced[:3]})")
    submission.write([(w, traced[w].curves) for w in sample_ids])
    return check_rows(submission.read(), sample_ids, limits)
