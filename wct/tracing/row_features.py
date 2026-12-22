"""Per-curve features that only the RowNet decoder knows (IDEAS N4, OpenSpec ``row-classifier``).

The mask pipeline's classifier (D20) sees a curve's geometry, the probability map and the scan along it
(``curve_features``). A RowNet curve also carries the network's own confidence: the presence of its slot on every
present row, how many crops its chain of joined tracks spans and how gappy it is between its first and last
present row. These columns are appended to ``curve_features`` for the RowNet curve classifier.
"""

from __future__ import annotations

import numpy as np

from wct.domain.types import FloatArray
from wct.tracing.row_stitch import RowCurve

ROW_FEATURE_NAMES: tuple[str, ...] = (
    "row_presence_mean",
    "row_presence_p10",
    "row_presence_min",
    "row_rows",
    "row_crops",
    "row_fill",
    "row_scan_share",
    "row_strength_rank",
)


def row_curve_features(curves: list[RowCurve], scan_rows: int) -> FloatArray:
    """Feature matrix of a well's decoded RowNet curves, one row per curve in ``ROW_FEATURE_NAMES`` order.

    Args:
        curves: The well's decoded curves.
        scan_rows: Output rows of the whole scan (``len(tiling.global_rows(n_crops))``).

    Returns:
        ``(len(curves), len(ROW_FEATURE_NAMES))`` float64 features; an empty ``(0, n)`` array for no curves.
    """
    out = np.zeros((len(curves), len(ROW_FEATURE_NAMES)), dtype=np.float64)
    if not curves:
        return out
    strength = np.array([c.presence * c.rows for c in curves])
    rank = strength.argsort().argsort() / max(len(curves) - 1, 1)
    for i, c in enumerate(curves):
        out[i] = (
            c.presence,
            c.presence_p10,
            c.presence_min,
            c.rows,
            c.crops,
            c.rows / max(c.span_rows, 1),
            c.rows / max(scan_rows, 1),
            rank[i],
        )
    return out
