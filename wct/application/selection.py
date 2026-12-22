"""Keep only the traced curves a scorer expects the metric to pair (IDEAS T2, DESIGN D20).

Adding a curve to a window always adds 0.5 to the metric's denominator (a pair turns a missed curve into a pair,
an unpaired curve is spurious), and adds F to the numerator only if it is paired. A curve with chance ``q`` of
being paired at score ``F`` therefore raises the window's score when ``q * F > S / 2``; with S near 0.7 and F near
0.9 the break-even chance is about 0.4. The threshold is tuned on b12 out of fold (``curve_classifier.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from wct.application.ports import CurveScorer, CurveTable, TaskMap, TwinCover, WindowAdd, WindowCut
from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.domain.errors import ConfigurationError
from wct.domain.types import FloatArray
from wct.domain.well import TracedWell


class JoinedCurveTable(CurveTable):
    """The columns of several tables side by side (e.g. scan and map features, then RowNet decoder features).

    Args:
        tables: The tables, in column order.
    """

    def __init__(self, *tables: CurveTable) -> None:
        if not tables:
            raise ConfigurationError("a joined curve table needs at least one table")
        self.tables = tables

    def features(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """Every table's features of ``curves``, concatenated column-wise."""
        out: FloatArray = np.hstack([t.features(well_id, curves) for t in self.tables])
        return out


def suppress_twins(
    chance: FloatArray, cover: FloatArray | None, threshold: float | FloatArray, overlap: float
) -> list[int]:
    """Indices of the kept curves, ascending, with twins of already kept curves suppressed.

    Curves are taken in falling chance, skipping those under their threshold; a curve is dropped when it and an
    already kept curve cover each other (either way) by at least ``overlap``.

    Args:
        chance: ``(n,)`` chances of being paired.
        cover: ``(n, n)`` cover shares between sources (``TwinCover``); None, or ``overlap`` >= 1, keeps every curve
            at or above the threshold.
        threshold: Smallest kept chance, one for all curves or ``(n,)`` per curve (e.g. by source).
        overlap: Smallest share that makes two curves twins.

    Returns:
        The kept indices in their original order.
    """
    kept: list[int] = []
    under = chance < threshold
    for i in np.argsort(-chance, kind="stable"):
        if under[i]:
            continue
        if cover is not None and overlap < 1.0 and any(cover[i, k] >= overlap or cover[k, i] >= overlap for k in kept):
            continue
        kept.append(int(i))
    return sorted(kept)


@dataclass(frozen=True)
class SelectJob:
    """Scores one well's curves and keeps those at or above the threshold (picklable for ``TaskMap``).

    Attributes:
        table: Computes the curves' features.
        scorer: Turns features into chances of being paired.
        threshold: Smallest kept chance.
        twins: Cover between the sources of a union run; with ``twin_overlap`` below 1, twins are suppressed
            (``suppress_twins``).
        twin_overlap: Smallest cover share that makes two curves of different sources twins; 1 turns it off.
        mask_threshold: Smallest kept chance of a mask curve of a union run (IDEAS K2a, D33); ``threshold`` then
            applies to RowNet curves only. None: ``threshold`` for every curve.
        source_column: Feature column that is 1 for RowNet curves (``src_rownet``); needed with ``mask_threshold``.
        window_cut: Cuts the kept curves per depth window (IDEAS K2b); None keeps them whole.
        window_add: Adds parts of dropped candidates per depth window after the cut (IDEAS K3); needs
            ``window_cut``. None adds nothing.
    """

    table: CurveTable
    scorer: CurveScorer
    threshold: float
    twins: TwinCover | None = None
    twin_overlap: float = 1.0
    mask_threshold: float | None = None
    source_column: int = -1
    window_cut: WindowCut | None = None
    window_add: WindowAdd | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ConfigurationError(f"selection threshold {self.threshold} is outside [0, 1]")
        if not 0.0 < self.twin_overlap <= 1.0:
            raise ConfigurationError(f"twin overlap {self.twin_overlap} is outside (0, 1]")
        if self.twin_overlap < 1.0 and self.twins is None:
            raise ConfigurationError("twin suppression needs the cover between sources (a union run)")
        if self.mask_threshold is not None:
            if not 0.0 <= self.mask_threshold <= 1.0:
                raise ConfigurationError(f"mask threshold {self.mask_threshold} is outside [0, 1]")
            if self.source_column < 0:
                raise ConfigurationError("a mask threshold needs the source column of a union run's features")
        if self.window_add is not None and self.window_cut is None:
            raise ConfigurationError("a window addition needs the window cut it follows")

    def __call__(self, well: TracedWell) -> TracedWell:
        """The well with only its kept curves, in their order."""
        curves = parse_curves(well.curves, well.well_id)
        if not curves:
            return well
        features = self.table.features(well.well_id, curves)
        chance = self.scorer.chance_paired(features)
        cover = self.twins.cover(well.well_id, curves) if self.twins is not None and self.twin_overlap < 1 else None
        threshold: float | FloatArray = self.threshold
        if self.mask_threshold is not None:
            threshold = np.where(features[:, self.source_column] > 0.5, self.threshold, self.mask_threshold)
        idx = suppress_twins(chance, cover, threshold, self.twin_overlap)
        kept = [curves[i] for i in idx]
        if self.window_cut is not None and idx:
            kept = self.window_cut.cut(kept, chance[idx], features[idx])
        if self.window_add is not None:
            kept = self.window_add.add(well.well_id, curves, chance, features, idx, kept)
        return TracedWell(well.well_id, encode_curves(kept), len(kept), well.seconds)


def select_curves(
    traced: Mapping[str, TracedWell],
    job: SelectJob,
    tasks: TaskMap,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, TracedWell]:
    """Applies ``job`` to every traced well.

    Args:
        traced: Traced wells by id.
        job: The selection.
        tasks: Runs ``job`` over the wells.
        progress: Called with (done, total) after every well.

    Returns:
        The wells with their kept curves.
    """
    out: dict[str, TracedWell] = {}
    for well in tasks.imap(job, list(traced.values())):
        out[well.well_id] = well
        if progress is not None:
            progress(len(out), len(traced))
    return out
