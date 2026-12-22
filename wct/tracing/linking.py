"""Linking curve fragments across vertical gaps (dashes, annotation gaps, faint ink).

Each fragment is summarised by its top and bottom pixel and its mean colour. The bottom of a fragment may be
linked to the top of one fragment below it; candidates are ranked by horizontal offset, gap and colour, the
cheapest first, with at most one successor and one predecessor per fragment. This is the host baseline's rule
(``wct.tracing.baseline`` keeps its own frozen copy), here as a reusable component that also returns the order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wct.domain.types import FloatArray


@dataclass(frozen=True)
class GapLinkConfig:
    """Settings of gap linking; the defaults are the host baseline's.

    Attributes:
        gap_max: Largest vertical gap, in rows.
        colour_max: Largest RGB distance between the mean colours of two linked fragments.
        overlap_rows: How far above a fragment's bottom another may start and still be linked below it.
        dx_base: Horizontal tolerance at zero gap, in pixels.
        dx_per_row: Extra horizontal tolerance per row of gap.
        gap_cost: Link cost per row of gap.
        colour_cost: Link cost per unit of colour distance.
    """

    gap_max: float = 1500.0
    colour_max: float = 110.0
    overlap_rows: float = 15.0
    dx_base: float = 12.0
    dx_per_row: float = 0.06
    gap_cost: float = 0.05
    colour_cost: float = 0.3


@dataclass(frozen=True)
class Fragments:
    """End points and colours of the fragments to link (all arrays of length n).

    Attributes:
        top_x: Column of the top pixel.
        top_y: Row of the top pixel.
        bottom_x: Column of the bottom pixel.
        bottom_y: Row of the bottom pixel.
        colour: ``(n, 3)`` mean RGB.
    """

    top_x: FloatArray
    top_y: FloatArray
    bottom_x: FloatArray
    bottom_y: FloatArray
    colour: FloatArray


class GapLinker:
    """Chains fragments into tracks, each track ordered top to bottom."""

    def __init__(self, config: GapLinkConfig | None = None) -> None:
        self.config = config or GapLinkConfig()

    def link(self, frags: Fragments) -> list[list[int]]:
        """Groups fragments into tracks.

        Args:
            frags: The fragments.

        Returns:
            Tracks as lists of fragment indices, each in link order (predecessor first); every fragment appears in
            exactly one track.
        """
        cfg = self.config
        n = len(frags.top_y)
        succ = np.full(n, -1, np.int64)
        pred = np.full(n, -1, np.int64)
        if n > 1:
            by_top = np.argsort(frags.top_y, kind="stable")
            top_sorted = frags.top_y[by_top]
            candidates: list[tuple[float, int, int]] = []
            for i in range(n):
                lo = np.searchsorted(top_sorted, frags.bottom_y[i] - cfg.overlap_rows)
                hi = np.searchsorted(top_sorted, frags.bottom_y[i] + cfg.gap_max, side="right")
                js = by_top[lo:hi]
                js = js[js != i]
                if len(js) == 0:
                    continue
                gap = np.maximum(frags.top_y[js] - frags.bottom_y[i], 0)
                dx = np.abs(frags.top_x[js] - frags.bottom_x[i])
                cd = np.linalg.norm(frags.colour[js] - frags.colour[i], axis=1)
                ok = (dx <= cfg.dx_base + cfg.dx_per_row * gap) & (cd <= cfg.colour_max)
                candidates += [
                    (float(d + cfg.gap_cost * g + cfg.colour_cost * c), i, int(j))
                    for j, g, d, c in zip(js[ok], gap[ok], dx[ok], cd[ok], strict=True)
                ]
            candidates.sort()
            root = list(range(n))

            def find(x: int) -> int:
                while root[x] != x:
                    root[x] = root[root[x]]
                    x = root[x]
                return x

            for _, i, j in candidates:
                if succ[i] >= 0 or pred[j] >= 0:
                    continue
                ri, rj = find(i), find(j)
                if ri == rj:
                    continue
                root[ri] = rj
                succ[i], pred[j] = j, i
        tracks: list[list[int]] = []
        for start in np.flatnonzero(pred < 0).tolist():
            track, cur = [start], start
            while succ[cur] >= 0:
                cur = int(succ[cur])
                track.append(cur)
            tracks.append(track)
        return tracks
