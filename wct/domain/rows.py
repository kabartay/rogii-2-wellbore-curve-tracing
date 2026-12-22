"""Curves as one x position per sampled row (IDEAS N4, DESIGN D23).

A per-row curve model predicts, for each curve it detects, the curve's x at every sampled row and whether the curve
is present there. These functions convert between that form and ``Curve`` polylines: ``sample_rows`` builds the
training targets from annotated curves, ``curve_from_rows`` turns predicted rows back into a submittable curve.
97.6% of annotated rows hold a single x within 8 px (120 b12 wells, 2026-12-05); the rest are sideways jumps
(scale wraps), which the row form keeps only as their first crossing.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from wct.domain.curves import Curve
from wct.domain.types import FloatArray

CROP_WIDTH = 1024
CROP_ROWS = 512
STRIDE = 2
OVERLAP = 128


def sample_rows(curve: Curve, rows: FloatArray) -> FloatArray:
    """The curve's x at each row of ``rows`` (NaN where no piece crosses that row).

    Where several segments cross a row (a sideways jump, a curve doubling back), the first crossing along the curve
    is kept.

    Args:
        curve: A polyline curve in scan pixels (x, y).
        rows: Ascending row positions (y) to sample at.

    Returns:
        ``(len(rows),)`` float64 x positions, NaN where the curve is absent.
    """
    out = np.full(len(rows), np.nan)
    taken = np.zeros(len(rows), dtype=bool)
    for piece in curve.pieces:
        if len(piece) == 1:
            hit = np.flatnonzero(rows == piece[0, 1])
            free = hit[~taken[hit]]
            out[free] = piece[0, 0]
            taken[free] = True
            continue
        x0, y0 = piece[:-1, 0], piece[:-1, 1]
        x1, y1 = piece[1:, 0], piece[1:, 1]
        lo = np.searchsorted(rows, np.minimum(y0, y1), side="left")
        hi = np.searchsorted(rows, np.maximum(y0, y1), side="right")
        count = np.maximum(hi - lo, 0)
        if not count.any():
            continue
        seg = np.repeat(np.arange(len(count)), count)
        offsets = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        row = lo[seg] + offsets
        dy = y1[seg] - y0[seg]
        t = np.where(dy != 0, (rows[row] - y0[seg]) / np.where(dy != 0, dy, 1.0), 0.0)
        x = x0[seg] + t * (x1[seg] - x0[seg])
        first_row, first = np.unique(row, return_index=True)  # seg ascends along the piece: first crossing wins
        free = ~taken[first_row]
        out[first_row[free]] = x[first[free]]
        taken[first_row[free]] = True
    return out


def present_runs(x: FloatArray, max_step: float = 0.0) -> list[tuple[int, int]]:
    """``[start, stop)`` index ranges of the runs of consecutive finite entries of ``x``.

    Args:
        x: ``(n,)`` x positions, NaN where absent.
        max_step: If positive, a run is also cut between two rows whose x differ by more than this.

    Returns:
        The runs in order.
    """
    present = np.isfinite(x)
    cut = np.zeros(len(x) + 1, dtype=bool)
    cut[1:-1] = present[1:] != present[:-1]
    cut[0], cut[-1] = bool(len(x) and present[0]), bool(len(x) and present[-1])
    if max_step > 0 and len(x) > 1:
        with np.errstate(invalid="ignore"):
            jump = present[1:] & present[:-1] & (np.abs(np.diff(x)) > max_step)
        cut[1:-1] |= jump
    edges = np.flatnonzero(cut)
    runs: list[tuple[int, int]] = []
    for a, b in pairwise(edges):
        if present[a]:
            runs.append((int(a), int(b)))
    return runs


def curve_from_rows(x: FloatArray, rows: FloatArray, min_points: int = 2, max_step: float = 0.0) -> Curve | None:
    """A curve whose pieces are the runs of consecutive finite entries of ``x``.

    Args:
        x: ``(n,)`` x positions, NaN where the curve is absent.
        rows: ``(n,)`` ascending row positions of ``x``.
        min_points: Runs shorter than this are dropped.
        max_step: If positive, a piece also ends where x jumps by more than this between consecutive rows.

    Returns:
        The curve, or None when no run is long enough.
    """
    if not np.isfinite(x).any():
        return None
    runs = [(a, b) for a, b in present_runs(x, max_step) if b - a >= min_points]
    pieces = [np.column_stack([x[a:b], rows[a:b]]) for a, b in runs]
    return Curve.from_pieces(pieces) if pieces else None


@dataclass(frozen=True)
class RowCrop:
    """Where one crop sits in its scan.

    Attributes:
        scale: Scaled pixels per native pixel (``width / scan width``).
        top: Native row of the crop's top edge.
        rows: Scaled rows of the crop.
        width: Scaled columns of the crop.
        stride: Scaled pixels per output row and per column bin.
    """

    scale: float
    top: float
    rows: int = CROP_ROWS
    width: int = CROP_WIDTH
    stride: int = STRIDE

    @classmethod
    def for_scan(cls, scan_width: int, top: float, rows: int = CROP_ROWS, width: int = CROP_WIDTH) -> RowCrop:
        """A crop of a scan ``scan_width`` native pixels wide whose top edge is native row ``top``."""
        return cls(scale=width / scan_width, top=top, rows=rows, width=width)

    @property
    def out_rows(self) -> int:
        """Output rows."""
        return self.rows // self.stride

    @property
    def out_cols(self) -> int:
        """Column bins."""
        return self.width // self.stride

    @property
    def native_rows(self) -> float:
        """Native rows the crop covers."""
        return self.rows / self.scale

    def row_centres(self) -> FloatArray:
        """Native y of the centre of every output row."""
        r = np.arange(self.out_rows, dtype=np.float64)
        centres: FloatArray = self.top + (r + 0.5) * self.stride / self.scale
        return centres

    def to_bins(self, x: FloatArray) -> FloatArray:
        """Native x to column-bin coordinates (bin ``c`` is centred at ``c``)."""
        bins: FloatArray = x * self.scale / self.stride - 0.5
        return bins

    def to_native(self, bins: FloatArray) -> FloatArray:
        """Inverse of ``to_bins``."""
        x: FloatArray = (bins + 0.5) * self.stride / self.scale
        return x


@dataclass(frozen=True)
class RowTiling:
    """Crops covering a whole scan top to bottom, overlapping by ``overlap`` scaled rows.

    Consecutive crops start ``rows - overlap`` scaled rows apart, a whole number of output rows, so output row ``r``
    of crop ``i`` is global output row ``i * out_step + r`` and overlapping crops share their output rows exactly.

    Attributes:
        scan_width: Native width of the scan.
        scan_height: Native height of the scan.
        rows: Scaled rows per crop.
        width: Scaled width of every crop.
        stride: Scaled pixels per output row and column bin.
        overlap: Scaled rows shared by consecutive crops (a multiple of ``2 * stride``).
    """

    scan_width: int
    scan_height: int
    rows: int = CROP_ROWS
    width: int = CROP_WIDTH
    stride: int = STRIDE
    overlap: int = OVERLAP

    @property
    def scale(self) -> float:
        """Scaled pixels per native pixel."""
        return self.width / self.scan_width

    @property
    def out_step(self) -> int:
        """Output rows between the tops of consecutive crops."""
        return (self.rows - self.overlap) // self.stride

    @property
    def out_overlap(self) -> int:
        """Output rows shared by consecutive crops."""
        return self.overlap // self.stride

    def crops(self) -> list[RowCrop]:
        """Every crop, top to bottom, until a crop's top passes the scan's last row."""
        step = (self.rows - self.overlap) / self.scale
        n = max(1, int(np.ceil(max(self.scan_height - self.overlap / self.scale, 1.0) / step)))
        return [RowCrop(self.scale, i * step, self.rows, self.width, self.stride) for i in range(n)]

    def global_rows(self, n_crops: int) -> FloatArray:
        """Native y of every global output row of ``n_crops`` crops."""
        n = (n_crops - 1) * self.out_step + self.rows // self.stride
        g = np.arange(n, dtype=np.float64)
        centres: FloatArray = (g + 0.5) * self.stride / self.scale
        return centres
