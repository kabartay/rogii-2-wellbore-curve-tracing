"""Ink colour of a curve: robust to skeletons and annotations that sit a pixel or two off the printed line."""

from __future__ import annotations

import heapq

import numpy as np

from wct.domain.types import ByteArray, FloatArray, IntArray

_OFFSETS = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)])


def ink_colour(image: ByteArray, ys: IntArray, xs: IntArray, max_samples: int = 400) -> FloatArray:
    """Median over (up to ``max_samples`` evenly spaced) pixels of the darkest pixel within 2 px of each.

    Args:
        image: ``(H, W, 3)`` RGB scan.
        ys: Rows of the curve's pixels.
        xs: Columns of the curve's pixels.
        max_samples: Most pixels sampled along the curve.

    Returns:
        RGB as three floats.
    """
    step = max(1, len(ys) // max_samples)
    rows = (ys[::step, None] + _OFFSETS[None, :, 0]).clip(0, image.shape[0] - 1)
    cols = (xs[::step, None] + _OFFSETS[None, :, 1]).clip(0, image.shape[1] - 1)
    pix = image[rows, cols].astype(np.float64)
    darkest = pix[np.arange(len(pix)), pix.sum(axis=2).argmin(axis=1)]
    out: FloatArray = np.median(darkest, axis=0)
    return out


_NEAR = np.array([(dy, dx) for dy in range(-1, 2) for dx in range(-1, 2)])


def ink_coverage(
    image: ByteArray,
    ys: IntArray,
    xs: IntArray,
    colour: FloatArray,
    max_distance: float = 80.0,
    max_samples: int = 2000,
) -> float:
    """Share of a curve's pixels with ink of its colour within 1 px: about 1 for a solid line, less when dashed.

    Args:
        image: ``(H, W, 3)`` RGB scan.
        ys: Rows of the curve's pixels.
        xs: Columns of the curve's pixels.
        colour: The curve's ink colour (``ink_colour``).
        max_distance: Largest RGB distance from ``colour`` that counts as ink.
        max_samples: Most pixels sampled along the curve (evenly spaced, so the share stays unbiased).

    Returns:
        The share in [0, 1]; 0 for an empty curve.
    """
    if len(ys) == 0:
        return 0.0
    step = max(1, len(ys) // max_samples)
    rows = (ys[::step, None] + _NEAR[None, :, 0]).clip(0, image.shape[0] - 1)
    cols = (xs[::step, None] + _NEAR[None, :, 1]).clip(0, image.shape[1] - 1)
    pix = image[rows, cols].astype(np.float64)
    nearest = np.linalg.norm(pix - colour[None, None, :], axis=2).min(axis=1)
    return float((nearest <= max_distance).mean())


def agglomerate_by_colour(
    sizes: IntArray, colours: FloatArray, edges: list[tuple[int, int]], max_distance: float, min_size: int
) -> IntArray:
    """Merges adjacent items into colour groups, closest first.

    A group's colour is the size-weighted mean of its items' colours, so long pieces dominate noisy short ones.
    Groups smaller than ``min_size`` (unreliable colour) merge with their closest-coloured neighbour before any
    other merge, whatever the distance. Merging stops when the closest adjacent pair of reliable groups is further
    apart than ``max_distance``.

    Args:
        sizes: Pixels of every item.
        colours: ``(n, 3)`` colour of every item.
        edges: Adjacent item pairs.
        max_distance: Largest RGB distance between two reliable groups that are merged.
        min_size: Groups below this size merge unconditionally.

    Returns:
        Group label of every item.
    """
    n = len(sizes)
    parent = list(range(n))
    size = sizes.astype(np.float64).copy()
    colour = colours.astype(np.float64).copy()
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for a, b in edges:
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)

    def priority(a: int, b: int) -> tuple[int, float]:
        return (0 if min(size[a], size[b]) < min_size else 1, float(np.linalg.norm(colour[a] - colour[b])))

    heap = [(*priority(a, b), a, b) for a in range(n) for b in neighbours[a] if a < b]
    heapq.heapify(heap)
    alive = [True] * n
    while heap:
        rank, dist, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or (rank, dist) != priority(a, b):
            continue
        if rank == 1 and dist > max_distance:
            break
        total = size[a] + size[b]
        colour[a] = (colour[a] * size[a] + colour[b] * size[b]) / total
        size[a] = total
        alive[b] = False
        parent[b] = a
        neighbours[a] |= neighbours[b]
        neighbours[a] -= {a, b}
        for c in neighbours[b] - {a}:
            neighbours[c].discard(b)
            neighbours[c].add(a)
        for c in neighbours[a]:
            heapq.heappush(heap, (*priority(a, c), min(a, c), max(a, c)))

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    return np.array([find(k) for k in range(n)], dtype=np.int64)
