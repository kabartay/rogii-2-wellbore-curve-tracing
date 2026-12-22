"""The evaluation zone of a well: the rectangles inside which the annotation is complete and scored."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from wct.domain.errors import AnnotationError
from wct.domain.types import BoolArray, FloatArray


@dataclass(frozen=True, eq=False)
class Zone:
    """A union of rectangles ``[x0, y0, x1, y1]`` with inclusive bounds, as the metric clips them.

    Attributes:
        rects: Read-only ``(k, 4)`` float array, ``k >= 1``.
    """

    rects: FloatArray

    def __post_init__(self) -> None:
        if self.rects.ndim != 2 or self.rects.shape[1] != 4 or len(self.rects) == 0:
            raise AnnotationError(f"zone has shape {self.rects.shape}, expected (k, 4) with k >= 1")
        self.rects.setflags(write=False)

    @classmethod
    def parse(cls, cell: object, where: str) -> Zone:
        """Parses a ``zone`` cell.

        Args:
            cell: JSON text (or decoded list) of ``[x0, y0, x1, y1]`` rectangles.
            where: Names the well in error messages.

        Returns:
            The zone.

        Raises:
            AnnotationError: If the cell is not a non-empty list of four-number rectangles.
        """
        try:
            data = json.loads(cell) if isinstance(cell, str) else cell
            rects = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise AnnotationError(f"{where}: zone is not a list of [x0, y0, x1, y1]") from exc
        if rects.ndim != 2 or rects.shape[1] != 4 or len(rects) == 0:
            raise AnnotationError(f"{where}: zone is not a non-empty list of [x0, y0, x1, y1]")
        return cls(rects)

    def contains(self, xy: FloatArray) -> BoolArray:
        """Which points lie inside the zone (bounds inclusive).

        Args:
            xy: ``(n, 2)`` points ``[x, y]``.

        Returns:
            ``(n,)`` boolean mask.
        """
        inside = np.zeros(len(xy), dtype=bool)
        for x0, y0, x1, y1 in self.rects:
            inside |= (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        return inside

    @property
    def y_range(self) -> tuple[float, float]:
        """Top and bottom row of the zone."""
        return float(self.rects[:, 1].min()), float(self.rects[:, 3].max())
