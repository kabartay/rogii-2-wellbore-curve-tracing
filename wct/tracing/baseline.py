"""Port of the host baseline's tracer (``curves_from_mask`` in the notebook asimandia/rogii-baseline-unet-2gpu-local).

Written from a reading of the notebook source, step for step (downloaded code is never executed here, so there
is no side-by-side test): threshold, skeleton, chains simplified with Douglas-Peucker (1 px), one curve per
connected component, components linked downwards by position and colour, the longest tracks kept. Chain pixels
stay in raster order, as in the notebook, not in path order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.measure import approximate_polygon

from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.scan import ScanKind
from wct.domain.tracer import Tracer
from wct.domain.types import ByteArray, FloatArray, IntArray
from wct.tracing.skeleton import JUNCTION_DEGREE, SkeletonGraph


@dataclass(frozen=True)
class BaselineConfig:
    """Settings of the baseline tracer; the defaults are the host notebook's.

    Attributes:
        threshold: Probability (0..1) at or above which a pixel is a curve pixel.
        min_link: Smallest skeleton component, in pixels, that is traced at all.
        min_track: Smallest linked track, in skeleton pixels, that is returned.
        max_curves: Most curves returned per well (the submission limit).
        gap_max: Largest vertical gap, in rows, bridged by a link.
        colour_max: Largest RGB distance between the mean colours of two linked components.
        overlap_rows: How far above a piece's bottom another piece may start and still be linked below it.
        dx_base: Horizontal tolerance of a link at zero gap, in pixels.
        dx_per_row: Extra horizontal tolerance per row of gap.
        gap_cost: Link cost per row of gap.
        colour_cost: Link cost per unit of colour distance.
        simplify_tol: Douglas-Peucker tolerance of the chain polylines, in pixels.
    """

    threshold: float = 0.15
    min_link: int = 20
    min_track: int = 100
    max_curves: int = 300
    gap_max: float = 1500.0
    colour_max: float = 110.0
    overlap_rows: float = 15.0
    dx_base: float = 12.0
    dx_per_row: float = 0.06
    gap_cost: float = 0.05
    colour_cost: float = 0.3
    simplify_tol: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ConfigurationError(f"threshold {self.threshold} is not in (0, 1]")
        if self.max_curves < 1:
            raise ConfigurationError(f"max_curves {self.max_curves} is below 1")


class BaselineTracer(Tracer):
    """The host baseline's skeleton-and-link tracer."""

    def __init__(self, config: BaselineConfig | None = None) -> None:
        self.config = config or BaselineConfig()

    def trace(self, prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> list[Curve]:  # noqa: ARG002
        """Traces one well; see the module docstring for the steps.

        Args:
            prob: ``(H, W)`` curve probability scaled to 0..255.
            image: ``(H, W, 3)`` RGB scan.
            kind: Storage kind of the scan (not used: the skeleton does not depend on it).

        Returns:
            At most ``max_curves`` curves, longest first.
        """
        cfg = self.config
        graph = SkeletonGraph.from_mask(prob >= int(cfg.threshold * 255))
        if graph.n_pixels < cfg.min_link:
            return []
        sizes = graph.component_sizes()
        pieces = self._pieces(graph, sizes)
        if not pieces:
            return []
        comps = np.array(sorted(pieces), dtype=np.int64)
        root = _UnionFind(comps)
        if len(comps) > 1:
            self._link(graph, image, sizes, comps, root)
        tracks: dict[int, list[int]] = {}
        for c in comps:
            tracks.setdefault(root.find(int(c)), []).append(int(c))
        ranked = sorted(
            ((sum(int(sizes[c]) for c in members), members) for members in tracks.values()),
            key=lambda t: -t[0],
        )
        kept = [members for total, members in ranked if total >= cfg.min_track][: cfg.max_curves]
        return [Curve.from_pieces(np.rint(p) for c in members for p in pieces[c]) for members in kept]

    def _pieces(self, graph: SkeletonGraph, sizes: IntArray) -> dict[int, list[FloatArray]]:
        """Simplified chain polylines grouped by component, skipping junctions and small components."""
        out: dict[int, list[FloatArray]] = {}
        for idx in graph.chains():
            if len(idx) < 3 or graph.degree[idx[0]] >= JUNCTION_DEGREE:
                continue
            comp = int(graph.component[idx[0]])
            if sizes[comp] < self.config.min_link:
                continue
            xy = np.column_stack([graph.xs[idx], graph.ys[idx]]).astype(np.float64)
            pts = approximate_polygon(xy, self.config.simplify_tol)
            if len(pts) >= 2:
                out.setdefault(comp, []).append(pts)
        return out

    def _link(self, graph: SkeletonGraph, image: ByteArray, sizes: IntArray, comps: IntArray, root: _UnionFind) -> None:
        """Joins the bottom of each component to the top of one below it, cheapest candidates first."""
        cfg = self.config
        n = graph.n_pixels
        order = np.argsort(graph.component, kind="stable")
        sorted_comp = graph.component[order]
        starts = np.flatnonzero(np.r_[True, sorted_comp[1:] != sorted_comp[:-1]])
        ends = np.r_[starts[1:], n] - 1
        first = dict(zip(sorted_comp[starts].tolist(), order[starts].tolist(), strict=True))
        last = dict(zip(sorted_comp[starts].tolist(), order[ends].tolist(), strict=True))
        top = np.array([first[int(c)] for c in comps])
        bottom = np.array([last[int(c)] for c in comps])
        ty, tx = graph.ys[top].astype(float), graph.xs[top].astype(float)
        by, bx = graph.ys[bottom].astype(float), graph.xs[bottom].astype(float)
        colour = self._mean_colours(graph, image, sizes)[comps]
        by_top = np.argsort(ty)
        top_sorted = ty[by_top]
        candidates: list[tuple[float, int, int]] = []
        for i in range(len(comps)):
            lo = np.searchsorted(top_sorted, by[i] - cfg.overlap_rows)
            hi = np.searchsorted(top_sorted, by[i] + cfg.gap_max, side="right")
            js = by_top[lo:hi]
            js = js[js != i]
            if len(js) == 0:
                continue
            gap = np.maximum(ty[js] - by[i], 0)
            dx = np.abs(tx[js] - bx[i])
            cd = np.linalg.norm(colour[js] - colour[i], axis=1)
            ok = (dx <= cfg.dx_base + cfg.dx_per_row * gap) & (cd <= cfg.colour_max)
            candidates += [
                (d + cfg.gap_cost * g + cfg.colour_cost * c, i, int(j))
                for j, g, d, c in zip(js[ok], gap[ok], dx[ok], cd[ok], strict=True)
            ]
        candidates.sort()
        has_next: set[int] = set()
        has_prev: set[int] = set()
        for _, i, j in candidates:
            if i in has_next or j in has_prev:
                continue
            ri, rj = root.find(int(comps[i])), root.find(int(comps[j]))
            if ri == rj:
                continue
            root.attach(ri, rj)
            has_next.add(i)
            has_prev.add(j)

    @staticmethod
    def _mean_colours(graph: SkeletonGraph, image: ByteArray, sizes: IntArray) -> FloatArray:
        """Mean RGB of every component's skeleton pixels, indexed by component label."""
        channels = [
            np.bincount(
                graph.component, weights=image[graph.ys, graph.xs, k].astype(float), minlength=graph.n_components
            )
            / np.maximum(sizes, 1)
            for k in range(3)
        ]
        return np.stack(channels, axis=1)


class _UnionFind:
    """Disjoint sets over component labels with path halving."""

    def __init__(self, labels: IntArray) -> None:
        self._parent = {int(c): int(c) for c in labels}

    def find(self, x: int) -> int:
        parent = self._parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def attach(self, child_root: int, parent_root: int) -> None:
        self._parent[child_root] = parent_root
