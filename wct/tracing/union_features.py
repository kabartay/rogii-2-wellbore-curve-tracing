"""Per-curve source features for a union of RowNet and mask curves (IDEAS R4, OpenSpec ``row-union``).

A union may hold several RowNet decodings (OpenSpec ``three-source-union``): each curve carries a source index, ``-1``
for the mask pipeline and ``k`` for the k-th RowNet decoding; curves from different sources are each other's twins.

When both pipelines draw the same annotated curve, the metric pairs one of the twins and leaves the other spurious,
so whether a curve has a twin from the other source, and which twin is the stronger, decides which to submit. Each
curve is sampled every 4 px (``curve_samples``) and its samples are looked up in the other source's curves.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from wct.domain.curves import Curve
from wct.domain.types import FloatArray, IntArray
from wct.tracing.curve_features import NEAR_PX, curve_samples

UNION_FEATURE_NAMES: tuple[str, ...] = (
    "src_rownet",
    "cross_near",
    "cross_near_longer",
    "cross_best_share",
)


MASK_SOURCE = -1
"""Source index of the mask pipeline's curves; RowNet decodings are 0, 1, ..."""

SOURCE_INDEX_NAME = "src_rownet_index"
"""Extra source feature of a union with several RowNet decodings: the decoding's index, -1 for mask curves."""


def source_features(curves: list[Curve], source: IntArray) -> FloatArray:
    """Feature matrix of a well's union curves, one row per curve in ``UNION_FEATURE_NAMES`` order.

    Args:
        curves: The well's curves from both sources.
        source: ``(len(curves),)`` source index per curve (``MASK_SOURCE`` for mask curves).

    Returns:
        ``(len(curves), len(UNION_FEATURE_NAMES))`` float64 features: the RowNet flag; the share of the curve's
        samples within ``NEAR_PX`` of any other-source curve; the same for other-source curves longer than it; the
        largest share within ``NEAR_PX`` of a single other-source curve. An empty ``(0, n)`` array for no curves.
    """
    n = len(curves)
    out = np.zeros((n, len(UNION_FEATURE_NAMES)), dtype=np.float64)
    if n == 0:
        return out
    pts = [curve_samples(c) for c in curves]
    trees = [cKDTree(p) for p in pts]
    lengths = np.array([c.length for c in curves])
    for i, p in enumerate(pts):
        near = np.zeros(len(p), dtype=bool)
        near_longer = np.zeros(len(p), dtype=bool)
        best = 0.0
        for j in np.flatnonzero(source != source[i]):
            d, _ = trees[j].query(p, distance_upper_bound=NEAR_PX + 1e-9)
            hit = np.isfinite(d)
            near |= hit
            if lengths[j] > lengths[i]:
                near_longer |= hit
            best = max(best, float(hit.mean()))
        out[i] = (float(source[i] != MASK_SOURCE), near.mean(), near_longer.mean(), best)
    return out


def twin_cover(curves: list[Curve], source: IntArray) -> FloatArray:
    """Pairwise cover between the two sources (twin suppression, ``row-union`` 2.2).

    Entry ``[i, j]`` is the share of curve i's samples within ``NEAR_PX`` of curve j when i and j come from different
    sources, and 0 otherwise.

    Args:
        curves: The well's curves from both sources.
        source: ``(len(curves),)`` source index per curve (``MASK_SOURCE`` for mask curves).

    Returns:
        ``(len(curves), len(curves))`` float64 shares in [0, 1].
    """
    n = len(curves)
    out = np.zeros((n, n), dtype=np.float64)
    pts = [curve_samples(c) for c in curves]
    trees = [cKDTree(p) for p in pts]
    for i, p in enumerate(pts):
        for j in np.flatnonzero(source != source[i]):
            d, _ = trees[j].query(p, distance_upper_bound=NEAR_PX + 1e-9)
            out[i, j] = float(np.isfinite(d).mean())
    return out
