"""Ports: what the use cases need from the outside world. Adapters implement them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, TypeVar

from wct.domain.curves import Curve
from wct.domain.scan import ScanKind
from wct.domain.types import ByteArray, FloatArray
from wct.domain.well import SolutionRow, TracedWell

T = TypeVar("T")
R = TypeVar("R")


class ImageSource(ABC):
    """RGB scans by well id."""

    @abstractmethod
    def image(self, well_id: str) -> ByteArray:
        """``(H, W, 3)`` uint8 RGB scan of a well."""

    def kind(self, well_id: str) -> ScanKind:  # noqa: ARG002
        """How the well's scan was stored; sources without that information report RGB."""
        return ScanKind.RGB


class ProbabilitySource(ABC):
    """Curve-probability maps by well id (a network's output, or an annotation mask for an oracle)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifies the source in run settings."""

    @abstractmethod
    def probability(self, well_id: str) -> ByteArray:
        """``(H, W)`` uint8 curve probability scaled to 0..255."""


class Annotations(ABC):
    """Annotated wells and named well sets."""

    @abstractmethod
    def well_set(self, name: str) -> list[str]:
        """Ids of a named set, in a fixed order."""

    @abstractmethod
    def solution(self, well_ids: Sequence[str]) -> list[SolutionRow]:
        """Annotation rows of the given wells, in the given order."""


class Scorer(ABC):
    """The competition metric."""

    @abstractmethod
    def score_per_well(
        self, solution: Sequence[SolutionRow], predictions: Mapping[str, str]
    ) -> dict[str, float | None]:
        """Score of every solution well (``None`` when nothing in its zone is scored).

        Args:
            solution: Annotated wells.
            predictions: JSON curves per well id; a missing well counts as empty.
        """


class RunStore(ABC):
    """Per-run settings, traced wells and scores."""

    @abstractmethod
    def open(self, run: str, settings: Mapping[str, Any]) -> None:
        """Creates the run, or checks that an existing run has the same settings."""

    @abstractmethod
    def traced(self, run: str) -> dict[str, TracedWell]:
        """Wells already traced in the run."""

    @abstractmethod
    def add_traced(self, run: str, well: TracedWell) -> None:
        """Records one traced well (durably, so a stopped run resumes)."""

    @abstractmethod
    def save_scores(self, run: str, scores: Mapping[str, float | None]) -> None:
        """Stores the per-well scores of the run."""

    @abstractmethod
    def scores(self, run: str) -> dict[str, float | None]:
        """Per-well scores of a scored run."""


class TaskMap(ABC):
    """Runs a picklable function over items, possibly in parallel, yielding results as they finish."""

    @abstractmethod
    def imap(self, fn: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Applies ``fn`` to every item; result order is unspecified."""


class SubmissionFile(ABC):
    """The submission file: ``id,curves`` rows in a zip, and the ids it must cover."""

    @abstractmethod
    def sample_ids(self) -> list[str]:
        """Ids of ``sample_submission.csv``, in its order (every one must appear once)."""

    @abstractmethod
    def write(self, rows: Sequence[tuple[str, str]]) -> None:
        """Writes ``(id, curves JSON)`` rows."""

    @abstractmethod
    def read(self) -> list[tuple[str, str]]:
        """Reads the written rows back, as Kaggle will."""


class CurveTable(ABC):
    """Per-curve features of a well's traced curves (``wct.tracing.curve_features``)."""

    @abstractmethod
    def features(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """``(len(curves), n_features)`` features, one row per curve in order."""


class TwinCover(ABC):
    """Pairwise cover between curves of two sources in a union run (OpenSpec ``row-union``)."""

    @abstractmethod
    def cover(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """``(n, n)`` shares: ``[i, j]`` of curve i lying along curve j of the other source, 0 within a source."""


class WindowCut(ABC):
    """Cuts kept curves down to the depth windows in which they are likely paired (IDEAS K2b, DESIGN D34)."""

    @abstractmethod
    def cut(self, curves: list[Curve], chances: FloatArray, features: FloatArray) -> list[Curve]:
        """The curves cut per window, curves left empty dropped.

        Args:
            curves: A well's kept curves.
            chances: Their chances of being paired (the curve classifier's).
            features: Their rows of the curve table.
        """


class WindowAdd(ABC):
    """Adds the parts of dropped candidates in the depth windows in which they are likely new pairs (IDEAS K3)."""

    @abstractmethod
    def add(
        self,
        well_id: str,
        candidates: list[Curve],
        chances: FloatArray,
        features: FloatArray,
        kept: list[int],
        output: list[Curve],
    ) -> list[Curve]:
        """The output with the added parts appended.

        Args:
            well_id: The well.
            candidates: All its candidate curves.
            chances: Their chances of being paired (the curve classifier's).
            features: Their rows of the curve table.
            kept: Indices of the candidates the selection kept (before any window cut).
            output: The selection's output (the kept curves after the window cut).
        """


class CurveScorer(ABC):
    """The chance that a traced curve is paired by the metric, from its features (IDEAS T2, DESIGN D20)."""

    @abstractmethod
    def chance_paired(self, features: FloatArray) -> FloatArray:
        """Chance in [0, 1] for every row of ``features``."""
