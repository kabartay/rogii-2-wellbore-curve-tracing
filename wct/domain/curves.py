"""Curves, the unit of both prediction and annotation, and their JSON form.

A curve is an ordered list of pieces. Consecutive pieces are separated by a gap: the metric never joins them,
and the JSON form writes ``null`` between them, e.g. ``[[10,0],[12,50],null,[15,400],[14,450]]``.
Points are ``[x, y]`` in source-image pixels (``x`` column, ``y`` row, origin top-left).
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from wct.domain.errors import AnnotationError
from wct.domain.types import FloatArray, JsonValue

SCORE_WINDOW = 1600  # rows per window of the metric's Curve-PQ (metric.py WINDOW)


@dataclass(frozen=True, eq=False)
class Curve:
    """One curve: pieces of a polyline separated by gaps.

    Attributes:
        pieces: Read-only ``(n, 2)`` float arrays of ``[x, y]`` points, top to bottom as traced. Every piece has
            at least one point.
    """

    pieces: tuple[FloatArray, ...]

    def __post_init__(self) -> None:
        for k, piece in enumerate(self.pieces):
            if piece.ndim != 2 or piece.shape[1] != 2 or len(piece) == 0:
                raise AnnotationError(f"curve piece {k} has shape {piece.shape}, expected (n, 2) with n >= 1")
            piece.setflags(write=False)

    @classmethod
    def from_pieces(cls, pieces: Iterable[ArrayLike]) -> Curve:
        """Builds a curve from array-likes of ``[x, y]`` points; empty pieces are dropped.

        Args:
            pieces: One ``(n, 2)`` array-like per piece.

        Returns:
            The curve, with float64 copies of the pieces.
        """
        arrays = [np.array(p, dtype=np.float64).reshape(-1, 2) for p in pieces]
        return cls(tuple(a for a in arrays if len(a)))

    @classmethod
    def from_json(cls, data: JsonValue, where: str = "curve") -> Curve:
        """Parses the JSON form of one curve (a list of points with ``null`` gaps).

        Args:
            data: The decoded JSON value of one curve.
            where: Names the curve in error messages (well id and index).

        Returns:
            The curve.

        Raises:
            AnnotationError: If ``data`` is not a list of ``[x, y]`` finite numbers and ``null`` entries, or
                holds no point at all.
        """
        if not isinstance(data, list):
            raise AnnotationError(f"{where}: expected a list of [x, y] points, got {type(data).__name__}")
        pieces: list[list[JsonValue]] = [[]]
        for point in data:
            if point is None:
                pieces.append([])
            else:
                pieces[-1].append(point)
        try:
            arrays: list[FloatArray] = [np.asarray(p, dtype=np.float64) for p in pieces if p]
        except (TypeError, ValueError) as exc:
            raise AnnotationError(f"{where}: points are not [x, y] numbers") from exc
        if not arrays:
            raise AnnotationError(f"{where}: no point")
        for a in arrays:
            if a.ndim != 2 or a.shape[1] != 2:
                raise AnnotationError(f"{where}: points are not [x, y] pairs")
            if not np.isfinite(a).all():
                raise AnnotationError(f"{where}: non-finite coordinates")
        return cls(tuple(arrays))

    def to_json(self) -> list[list[int] | None]:
        """JSON form with whole-pixel coordinates and ``None`` between pieces.

        Returns:
            A list ready for ``json.dumps``.
        """
        out: list[list[int] | None] = []
        for k, piece in enumerate(self.pieces):
            if k:
                out.append(None)
            out.extend([[int(x), int(y)] for x, y in np.rint(piece).astype(np.int64)])
        return out

    @property
    def n_points(self) -> int:
        """Number of points over all pieces."""
        return sum(len(p) for p in self.pieces)

    @property
    def length(self) -> float:
        """Polyline length in pixels, gaps excluded."""
        return float(sum(np.hypot(*np.diff(p, axis=0).T).sum() for p in self.pieces if len(p) > 1))

    @property
    def longest_piece(self) -> float:
        """Length in pixels of the longest piece."""
        return max((float(np.hypot(*np.diff(p, axis=0).T).sum()) for p in self.pieces if len(p) > 1), default=0.0)

    @property
    def max_abs_coordinate(self) -> float:
        """Largest absolute coordinate of any point."""
        return max(float(np.abs(p).max()) for p in self.pieces)

    @property
    def y_span(self) -> tuple[float, float]:
        """Top and bottom row reached by the curve."""
        return (min(float(p[:, 1].min()) for p in self.pieces), max(float(p[:, 1].max()) for p in self.pieces))

    def within_windows(self, kept: AbstractSet[int], window: float) -> Curve | None:
        """The parts of the curve inside the kept depth windows (IDEAS K2b).

        Window ``k`` holds rows ``[k * window, (k + 1) * window]``, as the metric's windows (aligned to multiples of
        the window). Segments crossing a window boundary are split there with an interpolated point, so the parts in
        kept windows are unchanged; a part that leaves a kept window and comes back starts a new piece.

        Args:
            kept: Indices of the windows to keep.
            window: Window height in rows.

        Returns:
            The kept parts as a curve, or None if nothing is left.
        """
        out: list[list[FloatArray]] = []
        for piece in self.pieces:
            current: list[FloatArray] = []
            if len(piece) == 1:
                if math.floor(piece[0, 1] / window) in kept:
                    out.append([piece[0]])
                continue
            for a, b in itertools.pairwise(piece):
                lo, hi = sorted((a[1], b[1]))
                cuts = [k * window for k in range(math.floor(lo / window) + 1, math.ceil(hi / window))]
                ts = sorted({0.0, 1.0, *((c - a[1]) / (b[1] - a[1]) for c in cuts)})
                points = [a + t * (b - a) for t in ts]
                for p, q in itertools.pairwise(points):
                    if math.floor((p[1] + q[1]) / 2 / window) in kept:
                        if not current or not np.array_equal(current[-1], p):
                            current.append(p)
                        current.append(q)
                    elif current:
                        out.append(current)
                        current = []
            if current:
                out.append(current)
        return Curve.from_pieces(out) if out else None

    def by_window(self, window: float) -> dict[int, Curve]:
        """The curve's part in every depth window it reaches, in one pass (``within_windows`` of each window alone).

        Args:
            window: Window height in rows.

        Returns:
            Window index to the curve's part in it.
        """
        parts: dict[int, list[list[FloatArray]]] = {}
        for piece in self.pieces:
            if len(piece) == 1:
                parts.setdefault(math.floor(piece[0, 1] / window), []).append([piece[0]])
                continue
            current: list[FloatArray] = []
            current_k: int | None = None
            for a, b in itertools.pairwise(piece):
                lo, hi = sorted((a[1], b[1]))
                cuts = [k * window for k in range(math.floor(lo / window) + 1, math.ceil(hi / window))]
                ts = sorted({0.0, 1.0, *((c - a[1]) / (b[1] - a[1]) for c in cuts)})
                points = [a + t * (b - a) for t in ts]
                for p, q in itertools.pairwise(points):
                    k = math.floor((p[1] + q[1]) / 2 / window)
                    if k != current_k:
                        if current:
                            parts.setdefault(current_k, []).append(current)  # type: ignore[arg-type]
                        current, current_k = [p], k
                    elif not np.array_equal(current[-1], p):
                        current.append(p)
                    current.append(q)
            if current:
                parts.setdefault(current_k, []).append(current)  # type: ignore[arg-type]
        return {k: Curve.from_pieces(v) for k, v in sorted(parts.items())}


def _is_empty(cell: object) -> bool:
    if cell is None:
        return True
    if isinstance(cell, float) and math.isnan(cell):
        return True
    return isinstance(cell, str) and not cell.strip()


def parse_curves(cell: object, where: str) -> list[Curve]:
    """Parses a ``curves`` cell of a solution or submission file.

    Args:
        cell: The JSON text of the cell; ``None``, NaN or an empty string mean no curve.
        where: Names the well in error messages.

    Returns:
        The curves in file order.

    Raises:
        AnnotationError: If the cell is not valid JSON or not a list of curves.
    """
    if _is_empty(cell):
        return []
    try:
        data = json.loads(cell) if isinstance(cell, str) else cell
    except ValueError as exc:
        raise AnnotationError(f"{where}: curves are not valid JSON") from exc
    if not isinstance(data, list):
        raise AnnotationError(f"{where}: expected a list of curves")
    return [Curve.from_json(c, f"{where} curve {k}") for k, c in enumerate(data)]


def encode_curves(curves: Sequence[Curve]) -> str:
    """Compact JSON of a well's curves: whole numbers, no spaces, ``null`` gaps.

    Args:
        curves: The curves of one well.

    Returns:
        The ``curves`` cell of a submission row.
    """
    return json.dumps([c.to_json() for c in curves], separators=(",", ":"))
