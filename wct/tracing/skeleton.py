"""The skeleton of a curve mask as a pixel graph: 8-neighbour edges, degrees, components and chains.

A *chain* is a run of skeleton pixels joined by edges that touch no junction (a pixel of degree 3 or more);
junction pixels end up as one-pixel chains of their own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.morphology import skeletonize

from wct.domain.types import BoolArray, IntArray

# Forward half of the 8-neighbourhood in raster order: every undirected edge is found exactly once.
_FORWARD = ((0, 1), (1, -1), (1, 0), (1, 1))
JUNCTION_DEGREE = 3


@dataclass(frozen=True, eq=False)
class SkeletonGraph:
    """Skeleton pixels in raster order with their graph structure.

    Attributes:
        ys: Row of every skeleton pixel.
        xs: Column of every skeleton pixel.
        degree: Number of 8-neighbours of every pixel on the skeleton.
        component: Connected-component label of every pixel.
        n_components: Number of components.
        chain: Chain label of every pixel.
        edge_a: First pixel of every undirected 8-neighbour edge.
        edge_b: Second pixel of every edge (each edge is listed once).
    """

    ys: IntArray
    xs: IntArray
    degree: IntArray
    component: IntArray
    n_components: int
    chain: IntArray
    edge_a: IntArray
    edge_b: IntArray

    @classmethod
    def from_mask(cls, mask: BoolArray) -> SkeletonGraph:
        """Thins a mask to a one-pixel skeleton and builds its graph.

        Args:
            mask: ``(H, W)`` boolean curve mask.

        Returns:
            The skeleton graph (possibly with no pixel).
        """
        return cls.from_skeleton(skeletonize(mask))

    @classmethod
    def from_skeleton(cls, skeleton: BoolArray) -> SkeletonGraph:
        """Builds the graph of an already thinned mask.

        Args:
            skeleton: ``(H, W)`` boolean one-pixel-wide skeleton.

        Returns:
            The skeleton graph.
        """
        height, width = skeleton.shape
        ys, xs = (v.astype(np.int64) for v in np.nonzero(skeleton))
        n = len(ys)
        if n == 0:
            empty = np.zeros(0, np.int64)
            return cls(ys, xs, empty, empty, 0, empty, empty, empty)
        key = ys * width + xs
        heads, tails = [], []
        for dy, dx in _FORWARD:
            ok = (xs + dx >= 0) & (xs + dx < width) & (ys + dy < height)
            target = key[ok] + dy * width + dx
            pos = np.searchsorted(key, target)
            pos[pos >= n] = n - 1
            hit = key[pos] == target
            heads.append(np.flatnonzero(ok)[hit])
            tails.append(pos[hit])
        a = np.concatenate(heads)
        b = np.concatenate(tails)
        degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        n_components, component = _components(a, b, n)
        plain = (degree[a] < JUNCTION_DEGREE) & (degree[b] < JUNCTION_DEGREE)
        _, chain = _components(a[plain], b[plain], n)
        return cls(
            ys, xs, degree.astype(np.int64), component, n_components, chain, a.astype(np.int64), b.astype(np.int64)
        )

    @property
    def n_pixels(self) -> int:
        """Number of skeleton pixels."""
        return len(self.ys)

    def component_sizes(self) -> IntArray:
        """Pixels per component, indexed by component label."""
        return np.bincount(self.component, minlength=self.n_components).astype(np.int64)

    def chains(self) -> list[IntArray]:
        """Pixel indices of every chain, each in raster order, chains ordered by label."""
        order = np.argsort(self.chain, kind="stable")
        return np.split(order, np.flatnonzero(np.diff(self.chain[order])) + 1)

    @property
    def is_junction(self) -> BoolArray:
        """Pixels with three or more skeleton neighbours."""
        return self.degree >= JUNCTION_DEGREE

    def ordered_chains(self) -> list[IntArray]:
        """Pixel indices of every chain that is not a junction pixel, in path order from one end to the other.

        A chain is a path (every pixel has at most two chain neighbours); a closed loop starts at its first pixel in
        raster order.

        Returns:
            One index array per chain, chains ordered by label.
        """
        n = self.n_pixels
        junction = self.is_junction
        plain = ~junction[self.edge_a] & ~junction[self.edge_b]
        src = np.concatenate([self.edge_a[plain], self.edge_b[plain]])
        dst = np.concatenate([self.edge_b[plain], self.edge_a[plain]])
        order = np.argsort(src, kind="stable")
        src, dst = src[order], dst[order]
        count = np.bincount(src, minlength=n)
        first = np.full(n, -1, np.int64)
        second = np.full(n, -1, np.int64)
        start = np.cumsum(count) - count
        has = count > 0
        first[has] = dst[start[has]]
        two = count > 1
        second[two] = dst[start[two] + 1]
        first_l, second_l = first.tolist(), second.tolist()
        out: list[IntArray] = []
        for members in self.chains():
            if junction[members[0]]:
                continue
            ends = members[count[members] <= 1]
            cur = int(ends[0]) if len(ends) else int(members[0])
            path, prev = [cur], -1
            for _ in range(len(members) - 1):
                nxt = first_l[cur] if first_l[cur] != prev else second_l[cur]
                if nxt < 0:
                    break
                prev, cur = cur, nxt
                path.append(cur)
            out.append(np.asarray(path, dtype=np.int64))
        return out

    def junction_clusters(self) -> IntArray:
        """Cluster label of every junction pixel (8-connected groups of junction pixels); -1 elsewhere."""
        junction = self.is_junction
        both = junction[self.edge_a] & junction[self.edge_b]
        _, labels = _components(self.edge_a[both], self.edge_b[both], self.n_pixels)
        out = np.full(self.n_pixels, -1, np.int64)
        out[junction] = labels[junction]
        return out


def _components(a: IntArray, b: IntArray, n: int) -> tuple[int, IntArray]:
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    return int(count), labels.astype(np.int64)
