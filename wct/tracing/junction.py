"""Junction-aware tracer: curves that touch or cross are separated where they meet.

Steps:

1. Threshold and thin the probability map to a skeleton; cut it into chains at junction pixels (degree >= 3) and
   order every chain's pixels along its path.
2. Junction clusters: 8-connected junction pixels, merged when a short connector chain joins two of them. Short
   spurs on a single cluster are dropped as skeleton noise. A *bridge* (a chain of at most ``bridge_max`` pixels
   between two clusters that each meet exactly three chain ends) is the shared stretch where two near-vertical
   curves overlap at a shallow crossing: it is dropped and its two clusters become one four-ended crossing.
3. At every cluster, pair the chain ends that continue each other: the outward directions must be nearly opposite
   (a turn of at most ``max_turn_deg``) and the chain colours close. Cheapest pairs first, each end at most once.
   A cluster with exactly two ends (a staircase corner or a touch) joins them unless they turn back.
4. Paired chains form paths; paths are oriented top to bottom and linked across vertical gaps
   (``wct.tracing.linking``), with a gap (``null``) between linked paths.
5. Tracks of at least ``min_track`` pixels are returned, longest first, at most ``max_curves``.

With ``crossings_only`` (key ``junction_x``) step 3 changes: chains meeting at a cluster stay one curve, as in
the baseline, except at a confident crossing: a cluster with exactly four ends whose best straight-through
pairing has both turns within ``max_turn_deg`` and beats every other pairing by ``crossing_margin_deg``. Such a
cluster is split into its two pairs. A curve is then a group of chains, each chain a piece.

With ``join_pieces`` (keys ``junction_xp`` and ``component_paths``) the chains of a curve are joined through its
junctions into long continuous pieces (straightest continuation first, every end paired when it can be). The
metric drops every piece shorter than 50 px inside a window, so a curve written as hundreds of short chains loses
much of its length before matching (DESIGN D8).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from skimage.measure import approximate_polygon

from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.scan import ScanKind
from wct.domain.tracer import Tracer
from wct.domain.types import ByteArray, FloatArray, IntArray
from wct.tracing.colour import agglomerate_by_colour, ink_colour, ink_coverage
from wct.tracing.linking import Fragments, GapLinkConfig, GapLinker
from wct.tracing.skeleton import SkeletonGraph


@dataclass(frozen=True)
class JunctionConfig:
    """Settings of the junction tracer.

    Attributes:
        threshold: Probability (0..1) at or above which a pixel is a curve pixel.
        connector_max: Chains shorter than this (pixels) are connectors between clusters or spurs, never curve parts.
        bridge_max: Longest shared stretch, in pixels, between the two halves of a shallow crossing.
        tangent_skip: Pixels next to a junction left out of the direction estimate (the skeleton bends there).
        tangent_px: Pixels used to estimate a chain end's direction.
        max_turn_deg: Largest turn through a junction for two ends to be paired.
        two_end_turn_deg: Largest turn through a cluster with exactly two ends.
        pair_colour_max: Largest RGB distance between paired chains.
        min_link: Smallest path, in pixels, that takes part in gap linking.
        min_track: Smallest track, in pixels, that is returned.
        max_curves: Most curves returned per well.
        simplify_tol: Douglas-Peucker tolerance of the output polylines, in pixels.
        crossings_only: Split only at confident four-ended crossings and keep every other junction joined.
        crossing_margin_deg: How much better (summed turn) the chosen crossing pairing must be than the next one;
            ``inf`` never splits.
        join_pieces: With ``crossings_only``, join a curve's chains through its junctions into long pieces.
        colour_join_max: With ``crossings_only``, chains meeting at a junction join only when their mean colours
            are this close (RGB distance); ``inf`` joins all, as the baseline does.
        colour_min_px: Chains shorter than this have no reliable colour and join their nearest-coloured neighbour.
        colour_agglomerative: Group a component's chains by agglomerative merging of size-weighted group colours
            (``colour_join_max`` stops it) instead of pairwise chain colours at each junction.
        ink_colour: Estimate colours from the darkest pixel near each skeleton pixel (``wct.tracing.colour``)
            instead of the mean under the skeleton.
        style_weight: With ``colour_agglomerative``, a chain's ink coverage (share of its pixels with ink of its
            colour within 1 px: about 1 for solid lines, less for dashed or dotted ones) times this weight joins
            its RGB colour as a fourth coordinate, so same-colour curves of different line style stay apart.
            0 leaves grouping by colour alone.
        share_bridges: With ``crossings_only``, a chain of one curve whose two end clusters both touch another
            curve that has no chain of its own between them is added to that curve too: two curves that run
            together on the same stroke and then part share the stroke (DESIGN D14).
        split_shared_strokes: With ``crossings_only``, split a group at shared strokes: a chain between two
            clusters where exactly three of the group's chain ends meet, with four distinct outer chains. Without
            those strokes (and the joins between the outer branches at their ends) the group's chains fall into
            connected components; each component of at least ``min_split_px`` pixels becomes its own curve and
            every shared stroke is added to each component it touches. Groups that stay connected are kept whole.
        min_split_px: Smallest component, in pixels, that a shared-stroke split may produce.
        gaps: Gap-linking settings.
    """

    threshold: float = 0.15
    connector_max: int = 6
    bridge_max: int = 80
    tangent_skip: int = 3
    tangent_px: int = 15
    max_turn_deg: float = 45.0
    two_end_turn_deg: float = 90.0
    pair_colour_max: float = 110.0
    min_link: int = 20
    min_track: int = 100
    max_curves: int = 300
    simplify_tol: float = 1.0
    crossings_only: bool = False
    crossing_margin_deg: float = 8.0
    join_pieces: bool = False
    colour_join_max: float = math.inf
    colour_min_px: int = 30
    ink_colour: bool = False
    colour_agglomerative: bool = False
    style_weight: float = 0.0
    share_bridges: bool = False
    split_shared_strokes: bool = False
    min_split_px: int = 500
    gaps: GapLinkConfig = field(default_factory=GapLinkConfig)

    def __post_init__(self) -> None:
        if self.style_weight < 0:
            raise ConfigurationError(f"style_weight {self.style_weight} is negative")
        if not 0.0 < self.threshold <= 1.0:
            raise ConfigurationError(f"threshold {self.threshold} is not in (0, 1]")
        if not 0.0 < self.max_turn_deg <= self.two_end_turn_deg <= 180.0:
            raise ConfigurationError("need 0 < max_turn_deg <= two_end_turn_deg <= 180")
        if self.tangent_px < 2 or self.connector_max < 1 or self.max_curves < 1 or self.tangent_skip < 0:
            raise ConfigurationError("tangent_px >= 2, connector_max >= 1, tangent_skip >= 0, max_curves >= 1 required")


@dataclass(frozen=True)
class _Chain:
    """A path-ordered chain with its colour and ink coverage (0 when not measured)."""

    pixels: IntArray
    colour: FloatArray
    coverage: float = 0.0


@dataclass(frozen=True)
class _Fragment:
    """Pixel pieces that form one curve before gap linking, with its top and bottom pixel."""

    pieces: list[IntArray]
    top: int
    bottom: int

    @property
    def size(self) -> int:
        return sum(len(p) for p in self.pieces)


_MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def _turn(d_out: FloatArray, d_in: FloatArray) -> float:
    """Degrees of turn when leaving one chain end and entering the other (0 = straight on)."""
    return math.degrees(math.acos(float(np.clip(-np.dot(d_out, d_in), -1.0, 1.0))))


class JunctionTracer(Tracer):
    """Separates touching and crossing curves at skeleton junctions; see the module docstring."""

    def __init__(self, config: JunctionConfig | None = None) -> None:
        self.config = config or JunctionConfig()

    def trace(self, prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> list[Curve]:  # noqa: ARG002
        """Traces one well.

        Args:
            prob: ``(H, W)`` curve probability scaled to 0..255.
            image: ``(H, W, 3)`` RGB scan.
            kind: Storage kind of the scan (not used: the skeleton does not depend on it).

        Returns:
            At most ``max_curves`` curves, longest first.
        """
        cfg = self.config
        graph = SkeletonGraph.from_mask(prob >= int(cfg.threshold * 255))
        if graph.n_pixels < cfg.min_track:
            return []
        chains, end_cluster = self._chains_and_clusters(graph, image)
        if cfg.crossings_only:
            fragments = self._groups(graph, chains, end_cluster)
        else:
            partner = self._pairs(graph, chains, end_cluster)
            paths = self._paths(graph, chains, partner, range(len(chains)))
            fragments = [_Fragment([p], int(p[0]), int(p[-1])) for p in paths]
        fragments = [f for f in fragments if f.size >= cfg.min_link]
        if not fragments:
            return []
        colours = np.array([self._colour(graph, image, np.concatenate(f.pieces)) for f in fragments])
        frags = Fragments(
            top_x=np.array([graph.xs[f.top] for f in fragments], dtype=float),
            top_y=np.array([graph.ys[f.top] for f in fragments], dtype=float),
            bottom_x=np.array([graph.xs[f.bottom] for f in fragments], dtype=float),
            bottom_y=np.array([graph.ys[f.bottom] for f in fragments], dtype=float),
            colour=colours,
        )
        tracks = GapLinker(cfg.gaps).link(frags)
        ranked = sorted(((sum(fragments[k].size for k in t), t) for t in tracks), key=lambda item: -item[0])
        kept = [t for size, t in ranked if size >= cfg.min_track][: cfg.max_curves]
        return [
            Curve.from_pieces(self._polyline(graph, piece) for k in t for piece in fragments[k].pieces) for t in kept
        ]

    def _chains_and_clusters(self, graph: SkeletonGraph, image: ByteArray) -> tuple[list[_Chain], list[list[int]]]:
        """Kept chains and, for each, the merged junction cluster at its start and end (-1 for a free end)."""
        cfg = self.config
        cluster = graph.junction_clusters()
        junction = graph.is_junction
        a, b = graph.edge_a, graph.edge_b
        mixed = junction[a] != junction[b]
        free = np.where(junction[a[mixed]], b[mixed], a[mixed])
        joint = np.where(junction[a[mixed]], a[mixed], b[mixed])
        touching: dict[int, set[int]] = {}
        for pixel, j in zip(free.tolist(), cluster[joint].tolist(), strict=True):
            touching.setdefault(pixel, set()).add(j)
        labels = sorted(set(cluster[junction].tolist()))
        parent = {c: c for c in labels}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def merge(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        def end_clusters(pixels: IntArray) -> list[int]:
            out = []
            for pixel in (int(pixels[0]), int(pixels[-1])):
                near = sorted(touching.get(pixel, set()))
                out.append(find(near[0]) if near else -1)
            return out

        long_chains: list[IntArray] = []
        for pixels in graph.ordered_chains():
            if len(pixels) >= cfg.connector_max:
                long_chains.append(pixels)
                continue
            near = sorted(touching.get(int(pixels[0]), set()) | touching.get(int(pixels[-1]), set()))
            for other in near[1:]:
                merge(other, near[0])
        first_ends = [end_clusters(p) for p in long_chains]
        degree: dict[int, int] = {}
        for pair in first_ends:
            for c in pair:
                if c >= 0:
                    degree[c] = degree.get(c, 0) + 1
        bridges = {
            k
            for k, (pixels, (c0, c1)) in enumerate(zip(long_chains, first_ends, strict=True))
            if len(pixels) <= cfg.bridge_max and min(c0, c1) >= 0 and c0 != c1 and degree[c0] == degree[c1] == 3
        }
        for k in bridges:
            merge(first_ends[k][0], first_ends[k][1])
        chains: list[_Chain] = []
        ends: list[list[int]] = []
        for k, pixels in enumerate(long_chains):
            if k in bridges:
                continue
            colour = self._colour(graph, image, pixels)
            coverage = ink_coverage(image, graph.ys[pixels], graph.xs[pixels], colour) if cfg.style_weight > 0 else 0.0
            chains.append(_Chain(pixels, colour, coverage))
            ends.append(end_clusters(pixels))
        return chains, ends

    def _grouping_features(self, chains: list[_Chain]) -> FloatArray:
        """Per chain: RGB colour, plus weighted ink coverage when ``style_weight`` is set."""
        colours: FloatArray = np.array([c.colour for c in chains], dtype=np.float64).reshape(-1, 3)
        if self.config.style_weight <= 0:
            return colours
        style = self.config.style_weight * np.array([c.coverage for c in chains], dtype=np.float64)
        return np.column_stack([colours, style])

    def _colour(self, graph: SkeletonGraph, image: ByteArray, pixels: IntArray) -> FloatArray:
        """Colour of a set of skeleton pixels: ink colour, or the mean under the skeleton."""
        if self.config.ink_colour:
            return ink_colour(image, graph.ys[pixels], graph.xs[pixels])
        mean: FloatArray = image[graph.ys[pixels], graph.xs[pixels]].reshape(-1, 3).mean(axis=0)
        return mean

    def _direction(self, graph: SkeletonGraph, pixels: IntArray, side: int) -> FloatArray:
        """Unit vector pointing out of a chain end (side 0 = start, 1 = end), in (x, y)."""
        cfg = self.config
        ordered = pixels if side == 0 else pixels[::-1]
        skip = min(cfg.tangent_skip, max(len(ordered) - 2, 0))
        seg = ordered[skip : skip + cfg.tangent_px]
        d = np.array([graph.xs[seg[0]] - graph.xs[seg[-1]], graph.ys[seg[0]] - graph.ys[seg[-1]]], dtype=float)
        norm = float(np.hypot(*d))
        return d / norm if norm > 0 else d

    def _pairs(
        self, graph: SkeletonGraph, chains: list[_Chain], ends: list[list[int]]
    ) -> dict[tuple[int, int], tuple[int, int]]:
        """Partner of every paired chain end, keyed by (chain, side)."""
        cfg = self.config
        at = self._ends_by_cluster(ends)
        partner: dict[tuple[int, int], tuple[int, int]] = {}
        for members in at.values():
            if len(members) < 2:
                continue
            limit = cfg.two_end_turn_deg if len(members) == 2 else cfg.max_turn_deg
            dirs = [self._direction(graph, chains[k].pixels, s) for k, s in members]
            candidates: list[tuple[float, int, int]] = []
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    if members[i][0] == members[j][0]:
                        continue
                    turn = _turn(dirs[i], dirs[j])
                    cd = float(np.linalg.norm(chains[members[i][0]].colour - chains[members[j][0]].colour))
                    if turn <= limit and cd <= cfg.pair_colour_max:
                        candidates.append((turn / limit + cd / cfg.pair_colour_max, i, j))
            candidates.sort()
            used: set[int] = set()
            for _, i, j in candidates:
                if i in used or j in used:
                    continue
                used.update((i, j))
                partner[members[i]] = members[j]
                partner[members[j]] = members[i]
        return partner

    def _ends_by_cluster(self, ends: list[list[int]]) -> dict[int, list[tuple[int, int]]]:
        """Chain ends (chain, side) meeting at every cluster."""
        at: dict[int, list[tuple[int, int]]] = {}
        for k, pair in enumerate(ends):
            for side, c in enumerate(pair):
                if c >= 0:
                    at.setdefault(c, []).append((k, side))
        return at

    def _crossing(
        self, graph: SkeletonGraph, chains: list[_Chain], members: list[tuple[int, int]]
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """The confident straight-through pairing of a four-ended cluster, as member indices, or None."""
        cfg = self.config
        dirs = [self._direction(graph, chains[k].pixels, s) for k, s in members]
        scored: list[tuple[float, tuple[tuple[int, int], tuple[int, int]]]] = []
        for matching in _MATCHINGS:
            total, valid = 0.0, True
            for i, j in matching:
                turn = _turn(dirs[i], dirs[j])
                cd = float(np.linalg.norm(chains[members[i][0]].colour - chains[members[j][0]].colour))
                valid &= members[i][0] != members[j][0] and turn <= cfg.max_turn_deg and cd <= cfg.pair_colour_max
                total += turn
            if valid:
                scored.append((total, matching))
        if not scored:
            return None
        scored.sort()
        runner_up = min(
            (sum(_turn(dirs[i], dirs[j]) for i, j in m) for m in _MATCHINGS if m != scored[0][1]),
            default=math.inf,
        )
        return scored[0][1] if runner_up - scored[0][0] >= cfg.crossing_margin_deg else None

    def _groups(self, graph: SkeletonGraph, chains: list[_Chain], ends: list[list[int]]) -> list[_Fragment]:
        """Chains joined at every cluster except confident crossings, which join only their straight pairs."""
        parent = list(range(len(chains)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def join(x: int, y: int) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        if self.config.colour_agglomerative:
            edges = [
                (members[i][0], members[j][0])
                for members in self._ends_by_cluster(ends).values()
                for i in range(len(members))
                for j in range(i + 1, len(members))
            ]
            labels = agglomerate_by_colour(
                np.array([len(c.pixels) for c in chains], dtype=np.int64),
                self._grouping_features(chains),
                edges,
                self.config.colour_join_max,
                self.config.colour_min_px,
            )
            for k, label in enumerate(labels.tolist()):
                join(k, label)
        for members in self._ends_by_cluster(ends).values() if not self.config.colour_agglomerative else []:
            crossing = self._crossing(graph, chains, members) if len(members) == 4 else None
            if crossing is not None:
                for i, j in crossing:
                    join(members[i][0], members[j][0])
            elif math.isinf(self.config.colour_join_max):
                for k, _ in members[1:]:
                    join(k, members[0][0])
            else:
                self._join_by_colour(chains, [k for k, _ in members], join)
        groups: dict[int, list[int]] = {}
        for k in range(len(chains)):
            groups.setdefault(find(k), []).append(k)
        partner = self._group_pairs(graph, chains, ends, [find(k) for k in range(len(chains))])
        if self.config.share_bridges:
            for root, extra in self._shared_bridges(ends, groups, find).items():
                groups[root] = groups[root] + extra
        units: list[tuple[list[int], Mapping[tuple[int, int], tuple[int, int]]]] = []
        for members_k in groups.values():
            split = self._split_shared(graph, chains, ends, members_k) if self.config.split_shared_strokes else None
            if split is None:
                units.append((members_k, partner))
            else:
                units.extend(split)
        out = []
        for members_k, pairs in units:
            raw = (
                self._paths(graph, chains, pairs, members_k)
                if self.config.join_pieces
                else [chains[k].pixels for k in members_k]
            )
            pieces = sorted(raw, key=lambda p: int(graph.ys[p].min()))
            pixels = np.concatenate(pieces)
            ys = graph.ys[pixels]
            out.append(_Fragment(pieces, int(pixels[np.argmin(ys)]), int(pixels[np.argmax(ys)])))
        return out

    def _split_shared(
        self, graph: SkeletonGraph, chains: list[_Chain], ends: list[list[int]], members: list[int]
    ) -> list[tuple[list[int], Mapping[tuple[int, int], tuple[int, int]]]] | None:
        """A group split at its shared strokes, with the chain-end pairing of every part; None to keep it whole.

        Args:
            graph: The skeleton graph.
            chains: All chains of the well.
            ends: End clusters of every chain (``-1`` for a free end).
            members: The group's chains.

        Returns:
            Per part: its chains (shared strokes included) and the pairing to build its paths with.
        """
        if len(members) < 5:
            return None
        at: dict[int, list[tuple[int, int]]] = {}
        for k in members:
            for side, c in enumerate(ends[k]):
                if c >= 0:
                    at.setdefault(c, []).append((k, side))
        strokes: dict[int, tuple[list[int], list[int]]] = {}
        through: list[tuple[int, int]] = []
        for k in members:
            c0, c1 = ends[k]
            if min(c0, c1) < 0 or c0 == c1 or len(at[c0]) != 3 or len(at[c1]) != 3:
                continue
            ends0 = [e for e in at[c0] if e[0] != k]
            ends1 = [e for e in at[c1] if e[0] != k]
            outer0, outer1 = [m for m, _ in ends0], [m for m, _ in ends1]
            if len(set(outer0) | set(outer1)) == 4 and k not in outer0 + outer1:
                strokes[k] = (outer0, outer1)
                through.extend(self._through_stroke(graph, chains, k, ends0, ends1))
        if not strokes:
            return None
        cut = {frozenset(pair) for o0, o1 in strokes.values() for pair in (o0, o1)}
        parent = {k: k for k in members if k not in strokes}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for ends_here in at.values():
            ks = sorted({k for k, _ in ends_here if k not in strokes})
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    if frozenset((ks[i], ks[j])) not in cut:
                        ri, rj = find(ks[i]), find(ks[j])
                        if ri != rj:
                            parent[ri] = rj
        for a, b in through:
            if a in parent and b in parent:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
        parts: dict[int, list[int]] = {}
        for k in parent:
            parts.setdefault(find(k), []).append(k)
        if (
            len(parts) < 2
            or min(sum(len(chains[k].pixels) for k in p) for p in parts.values()) < self.config.min_split_px
        ):
            return None
        root_of = {k: find(k) for k in parent}
        roots_of_stroke: dict[int, set[int]] = {k: set() for k in strokes}
        changed = True
        while changed:  # a stroke next to other strokes takes their parts (consecutive shared strokes)
            changed = False
            for k, (o0, o1) in strokes.items():
                found = {root_of[m] for m in o0 + o1 if m in root_of}
                found |= {r for m in o0 + o1 if m in roots_of_stroke for r in roots_of_stroke[m]}
                if not found <= roots_of_stroke[k]:
                    roots_of_stroke[k] |= found
                    changed = True
        for k, roots in roots_of_stroke.items():
            for root in roots:
                parts[root].append(k)
        out: list[tuple[list[int], Mapping[tuple[int, int], tuple[int, int]]]] = []
        for part in parts.values():
            sub = [-1] * len(chains)
            for k in part:
                sub[k] = 0
            out.append((part, self._group_pairs(graph, chains, ends, sub, only=set(part))))
        return out

    def _through_stroke(
        self,
        graph: SkeletonGraph,
        chains: list[_Chain],
        stroke: int,
        ends0: list[tuple[int, int]],
        ends1: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Which outer chain at one end of a shared stroke continues into which at the other.

        The straighter continuation of the stroke at one end belongs to the same curve as the straighter one at the
        other end: one curve runs along the stroke, the other leaves it at an angle on both sides.

        Args:
            graph: The skeleton graph.
            chains: All chains of the well.
            stroke: The shared chain; its side 0 is at the cluster of ``ends0``.
            ends0: The two outer chain ends (chain, side) at the stroke's side-0 cluster.
            ends1: The two outer chain ends at its side-1 cluster.

        Returns:
            Two (chain at side 0, chain at side 1) pairs.
        """
        pixels = chains[stroke].pixels
        in0, in1 = self._direction(graph, pixels, 0), self._direction(graph, pixels, 1)
        t0 = [_turn(self._direction(graph, chains[k].pixels, side), in0) for k, side in ends0]
        t1 = [_turn(in1, self._direction(graph, chains[k].pixels, side)) for k, side in ends1]
        if (t0[0] <= t0[1]) == (t1[0] <= t1[1]):
            return [(ends0[0][0], ends1[0][0]), (ends0[1][0], ends1[1][0])]
        return [(ends0[0][0], ends1[1][0]), (ends0[1][0], ends1[0][0])]

    @staticmethod
    def _shared_bridges(
        ends: list[list[int]], groups: dict[int, list[int]], find: Callable[[int], int]
    ) -> dict[int, list[int]]:
        """Chains to add to other groups: both end clusters touch the group, which has no chain between them.

        Args:
            ends: End clusters of every chain (``-1`` for a free end).
            groups: Chains of every group, by group root.
            find: Group root of a chain.

        Returns:
            Extra chains per group root.
        """
        at: dict[int, set[int]] = {}
        spans: dict[int, set[frozenset[int]]] = {}
        for root, members in groups.items():
            for k in members:
                for c in ends[k]:
                    if c >= 0:
                        at.setdefault(c, set()).add(root)
                if min(ends[k]) >= 0:
                    spans.setdefault(root, set()).add(frozenset(ends[k]))
        extra: dict[int, list[int]] = {}
        for k, (c0, c1) in enumerate(ends):
            if min(c0, c1) < 0 or c0 == c1:
                continue
            span = frozenset((c0, c1))
            for root in (at.get(c0, set()) & at.get(c1, set())) - {find(k)}:
                if span not in spans.get(root, set()):
                    extra.setdefault(root, []).append(k)
        return extra

    def _join_by_colour(self, chains: list[_Chain], ks: list[int], join: Callable[[int, int], None]) -> None:
        """Joins chains meeting at one cluster when their colours are close.

        A short chain (unreliable colour) joins its nearest-coloured neighbour.
        """
        cfg = self.config
        distinct = sorted(set(ks))
        for a in distinct:
            dists = [(float(np.linalg.norm(chains[a].colour - chains[b].colour)), b) for b in distinct if b != a]
            if not dists:
                continue
            for d, b in dists:
                if d <= cfg.colour_join_max and b > a:
                    join(a, b)
            if len(chains[a].pixels) < cfg.colour_min_px:
                join(a, min(dists)[1])

    def _group_pairs(
        self,
        graph: SkeletonGraph,
        chains: list[_Chain],
        ends: list[list[int]],
        group_of: list[int],
        only: set[int] | None = None,
    ) -> dict[tuple[int, int], tuple[int, int]]:
        """Pairs chain ends of the same curve at every cluster, straightest first, with no turn limit.

        Args:
            graph: The skeleton graph.
            chains: All chains of the well.
            ends: End clusters of every chain.
            group_of: Group of every chain.
            only: If given, pair only the ends of these chains.
        """
        if not self.config.join_pieces:
            return {}
        partner: dict[tuple[int, int], tuple[int, int]] = {}
        for members in self._ends_by_cluster(ends).values():
            buckets: dict[int, list[tuple[int, int]]] = {}
            for m in members:
                if only is None or m[0] in only:
                    buckets.setdefault(group_of[m[0]], []).append(m)
            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                dirs = [self._direction(graph, chains[k].pixels, s) for k, s in bucket]
                candidates = sorted(
                    (_turn(dirs[i], dirs[j]), i, j)
                    for i in range(len(bucket))
                    for j in range(i + 1, len(bucket))
                    if bucket[i][0] != bucket[j][0]
                )
                used: set[int] = set()
                for _, i, j in candidates:
                    if i in used or j in used:
                        continue
                    used.update((i, j))
                    partner[bucket[i]] = bucket[j]
                    partner[bucket[j]] = bucket[i]
        return partner

    def _paths(
        self,
        graph: SkeletonGraph,
        chains: list[_Chain],
        partner: Mapping[tuple[int, int], tuple[int, int]],
        subset: Iterable[int],
    ) -> list[IntArray]:
        """Pixel paths through paired chain ends, covering the chains in ``subset``, each oriented top to bottom."""
        ks = list(subset)
        visited = {k: False for k in ks}
        starts = [k for k in ks if (k, 0) not in partner or (k, 1) not in partner]
        open_ended = set(starts)
        order = starts + [k for k in ks if k not in open_ended]
        paths: list[IntArray] = []
        for first in order:
            if visited[first]:
                continue
            side = 0 if (first, 0) not in partner else 1
            if (first, 0) in partner and (first, 1) in partner:
                side = 0  # a loop: start anywhere
            parts: list[IntArray] = []
            k, entry = first, side
            while not visited.get(k, True):
                visited[k] = True
                pixels = chains[k].pixels
                parts.append(pixels if entry == 0 else pixels[::-1])
                exit_end = (k, 1 - entry)
                if exit_end not in partner:
                    break
                k, entry = partner[exit_end]
            path = np.concatenate(parts)
            if graph.ys[path[0]] > graph.ys[path[-1]]:
                path = path[::-1]
            paths.append(path)
        return paths

    def _polyline(self, graph: SkeletonGraph, path: IntArray) -> FloatArray:
        xy = np.column_stack([graph.xs[path], graph.ys[path]]).astype(np.float64)
        result: FloatArray = approximate_polygon(xy, self.config.simplify_tol)
        return result
