"""Trace a set of wells, score them with the official metric, compare runs."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from wct.application.ports import Annotations, ImageSource, ProbabilitySource, RunStore, Scorer, TaskMap
from wct.domain.curves import encode_curves
from wct.domain.limits import SubmissionLimits
from wct.domain.stats import PairedComparison, paired_bootstrap
from wct.domain.tracer import Tracer
from wct.domain.well import TracedWell


@dataclass(frozen=True)
class RunSettings:
    """What a run is: a run directory holds results of exactly one setting.

    Attributes:
        tracer: Tracer registry key.
        source: Name of the probability source (``masks`` for the annotation oracle, or a prediction run).
        well_set: Name of the well set.
    """

    tracer: str
    source: str
    well_set: str


@dataclass(frozen=True)
class TraceJob:
    """Traces one well; picklable, so that worker processes can run it.

    Attributes:
        images: Where scans come from.
        probabilities: Where probability maps come from.
        tracer: The tracer.
        limits: Submission limits applied to the tracer's output.
    """

    images: ImageSource
    probabilities: ProbabilitySource
    tracer: Tracer
    limits: SubmissionLimits

    def __call__(self, well_id: str) -> TracedWell:
        """Loads, traces and encodes one well."""
        start = time.perf_counter()
        curves = self.tracer.trace(
            self.probabilities.probability(well_id), self.images.image(well_id), self.images.kind(well_id)
        )
        curves = self.limits.fit(curves, well_id)
        return TracedWell(well_id, encode_curves(curves), len(curves), time.perf_counter() - start)


@dataclass(frozen=True)
class RunSummary:
    """Headline numbers of a scored run.

    Attributes:
        run: Run name.
        n_wells: Wells in the set.
        n_scored: Wells the metric scored.
        score: Mean Curve-PQ over scored wells.
        mean_curves: Mean predicted curves per well.
        mean_seconds: Mean tracing time per well.
    """

    run: str
    n_wells: int
    n_scored: int
    score: float
    mean_curves: float
    mean_seconds: float


def trace_wells(
    run: str,
    settings: Mapping[str, Any],
    ids: Sequence[str],
    job: TraceJob,
    tasks: TaskMap,
    store: RunStore,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, TracedWell]:
    """Traces every well of ``ids`` not yet traced in the run (a stopped run resumes where it stopped).

    Args:
        run: Run name (directory under ``runs/``).
        settings: The run's settings as stored; an existing run must have been made with the same.
        ids: Wells to trace.
        job: Traces one well.
        tasks: Runs ``job`` over wells.
        store: Run storage.
        progress: Called with (done, total) after every traced well.

    Returns:
        Every traced well of the run, including wells traced earlier.

    Raises:
        RunConflictError: If the run exists with other settings.
    """
    store.open(run, settings)
    done = store.traced(run)
    todo = [w for w in ids if w not in done]
    for k, traced in enumerate(tasks.imap(job, todo), start=1):
        store.add_traced(run, traced)
        done[traced.well_id] = traced
        if progress is not None:
            progress(len(ids) - len(todo) + k, len(ids))
    return done


def evaluate(
    run: str,
    settings: RunSettings,
    annotations: Annotations,
    job: TraceJob,
    tasks: TaskMap,
    scorer: Scorer,
    store: RunStore,
    limit: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    only: Collection[str] | None = None,
) -> RunSummary:
    """Traces every well of the set not yet traced in the run, then scores the whole set.

    Args:
        run: Run name (directory under ``runs/``).
        settings: The run's settings; an existing run must have been made with the same.
        annotations: Well sets and annotation rows.
        job: Traces one well.
        tasks: Runs ``job`` over wells.
        scorer: The official metric.
        store: Run storage.
        limit: Trace only the first ``limit`` wells of the set (a quick look; scored on those wells only).
        progress: Called with (done, total) after every traced well.
        only: If given, keep only these wells of the set (e.g. the wells a kernel wrote maps for).

    Returns:
        The run summary.
    """
    ids = annotations.well_set(settings.well_set)
    if only is not None:
        ids = [w for w in ids if w in only]
    if limit is not None:
        ids = ids[:limit]
    done = trace_wells(run, {**asdict(settings), "limit": limit}, ids, job, tasks, store, progress)
    predictions = {w: done[w].curves for w in ids}
    scores = scorer.score_per_well(annotations.solution(ids), predictions)
    store.save_scores(run, scores)
    return summarize(run, scores, [done[w] for w in ids])


def summarize(run: str, scores: Mapping[str, float | None], traced: list[TracedWell]) -> RunSummary:
    """Summary of a run from its per-well scores and traced wells."""
    values = [v for v in scores.values() if v is not None]
    return RunSummary(
        run=run,
        n_wells=len(scores),
        n_scored=len(values),
        score=float(np.mean(values)) if values else float("nan"),
        mean_curves=float(np.mean([t.n_curves for t in traced])) if traced else 0.0,
        mean_seconds=float(np.mean([t.seconds for t in traced])) if traced else 0.0,
    )


def compare(store: RunStore, run_a: str, run_b: str, weights: Mapping[str, float] | None = None) -> PairedComparison:
    """Paired bootstrap of ``A - B`` over the wells both runs scored, optionally weighted per well."""
    a = {w: v for w, v in store.scores(run_a).items() if v is not None}
    b = {w: v for w, v in store.scores(run_b).items() if v is not None}
    return paired_bootstrap(a, b, weights=weights)
