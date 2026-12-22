"""Rows of the annotation files, kept as the metric reads them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolutionRow:
    """One annotated well as in ``train_curves_bNN.csv`` (the hidden solution has the same columns).

    Attributes:
        well_id: 8-character well id.
        curves: JSON text of the annotated curves.
        zone: JSON text of the evaluation zone.
    """

    well_id: str
    curves: str
    zone: str


@dataclass(frozen=True)
class TracedWell:
    """The tracer's output for one well.

    Attributes:
        well_id: Well id.
        curves: JSON text of the predicted curves, within the submission limits.
        n_curves: Number of predicted curves.
        seconds: Wall time of loading and tracing the well.
    """

    well_id: str
    curves: str
    n_curves: int
    seconds: float
