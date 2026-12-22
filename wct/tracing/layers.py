"""Colour layers: extra curves for inks that run inside another curve's stroke.

Log curves of different colours often run on top of each other for long stretches, within a few pixels (DESIGN
D15, FINDINGS F5). The probability map and its skeleton see one stroke there, so a tracer returns one curve; the
scan still shows the other inks. The metric matches curves within 4 px, so a copy of the path that follows each
other ink present along it can match those curves.

For every curve of an inner tracer, rows of the scan across the curve (``half_width`` pixels on both sides, every
``step`` pixels along it) are classified into colour bins: 12 hue bins for saturated pixels and one bin for black.
A bin other than the curve's own dominant bin that is present along at least ``min_share`` of the curve and over
at least ``min_length`` pixels becomes a layer curve: the mean column of that bin's pixels, in runs where the bin
is present (gaps up to ``max_gap`` samples bridged). A layer that mostly lies within 4 px of an existing curve of
its own colour is dropped (that curve is already traced). With ``skip_palette``, palette scans get no layers (D18).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon

from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.scan import ScanKind
from wct.domain.tracer import Tracer
from wct.domain.types import BoolArray, ByteArray, FloatArray, IntArray

N_HUE_BINS = 12
BLACK = N_HUE_BINS
N_BINS = N_HUE_BINS + 1
COVERED_PX = 4.0


@dataclass(frozen=True)
class LayerConfig:
    """Settings of the colour-layer search.

    Attributes:
        step: Distance between samples along a curve, in pixels.
        half_width: Pixels on each side of the curve, along the row, searched for ink.
        min_px: Pixels of a bin in one row sample for the bin to count as present there.
        min_saturation: Smallest saturation (0..1) of a coloured pixel.
        black_value: Largest value (0..1, max of RGB) of a black pixel.
        min_share: Smallest share of a curve's samples where a bin is present for it to become a layer.
        min_length: Smallest length, in pixels, over which a layer's bin is present.
        max_gap: Longest run of samples without the bin that a layer bridges.
        min_run: Shortest run of samples kept in a layer.
        include_black: Whether black (not only saturated colours) can become a layer.
        simplify_tol: Douglas-Peucker tolerance of layer polylines, in pixels.
        skip_palette: Whether palette scans get no layers (their colour fringes become false layers; D18).
    """

    step: float = 2.0
    half_width: int = 6
    min_px: int = 2
    min_saturation: float = 0.35
    black_value: float = 0.30
    min_share: float = 0.3
    min_length: float = 1000.0
    max_gap: int = 15
    min_run: int = 25
    include_black: bool = True
    simplify_tol: float = 1.0
    skip_palette: bool = False

    def __post_init__(self) -> None:
        if self.step <= 0 or self.half_width < 1 or self.min_px < 1 or not 0 < self.min_share <= 1:
            raise ConfigurationError(f"layer config out of range: {self}")


def colour_bins(pixels: ByteArray, cfg: LayerConfig) -> IntArray:
    """Colour bin of every pixel: hue bin 0..11 for saturated pixels, ``BLACK`` for dark ones, -1 otherwise.

    Args:
        pixels: ``(..., 3)`` uint8 RGB.
        cfg: Saturation and darkness thresholds.

    Returns:
        Bins with the leading shape of ``pixels``.
    """
    rgb = pixels.astype(np.float64) / 255.0
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    delta = mx - mn
    sat = np.where(mx > 0, delta / np.maximum(mx, 1e-9), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    safe = np.maximum(delta, 1e-9)
    hue = np.where(
        mx == r, ((g - b) / safe) % 6.0, np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)
    )  # 0..6, sextants of the colour wheel
    bins = np.full(mx.shape, -1, dtype=np.int64)
    coloured = (sat >= cfg.min_saturation) & (mx > cfg.black_value)
    bins[coloured] = (np.floor(hue[coloured] * 2.0).astype(np.int64)) % N_HUE_BINS
    bins[mx <= cfg.black_value] = BLACK
    return bins


def _resample(piece: FloatArray, step: float) -> FloatArray:
    """Points every ``step`` pixels along a polyline (its vertices' path)."""
    if len(piece) < 2:
        return piece
    seg = np.diff(piece, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    t = np.arange(0.0, cum[-1] + 1e-9, step)
    x = np.interp(t, cum, piece[:, 0])
    y = np.interp(t, cum, piece[:, 1])
    out: FloatArray = np.column_stack([x, y])
    return out


def _runs(present: BoolArray, max_gap: int, min_run: int) -> list[tuple[int, int]]:
    """Index ranges [start, stop) of runs of ``present``, bridging gaps up to ``max_gap``, at least ``min_run`` long."""
    idx = np.flatnonzero(present)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    stops = np.concatenate([idx[breaks], [idx[-1]]]) + 1
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True) if b - a >= min_run]


@dataclass(frozen=True)
class _Sampled:
    """A curve sampled along its pieces: per piece the sample points, per bin presence and mean column."""

    points: list[FloatArray]
    present: list[BoolArray]  # (n, N_BINS) per piece
    column: list[FloatArray]  # (n, N_BINS) per piece; NaN where absent
    centre: list[IntArray]  # (n,) per piece: bin of the ink pixel nearest the curve, -1 if none

    def own_bin(self) -> int:
        """The curve's own colour: the commonest bin of the ink nearest its centre line (-1 if none)."""
        centre = np.concatenate(self.centre)
        centre = centre[centre >= 0]
        return int(np.bincount(centre, minlength=N_BINS).argmax()) if len(centre) else -1

    def share(self) -> FloatArray:
        counts = sum(p.sum(axis=0) for p in self.present)
        total = sum(len(p) for p in self.present)
        out: FloatArray = np.asarray(counts, dtype=np.float64) / max(total, 1)
        return out


class LayerTracer(Tracer):
    """Runs an inner tracer, then adds a colour-layer curve for every other ink running inside a curve's stroke."""

    def __init__(self, inner: Tracer, config: LayerConfig | None = None) -> None:
        self.inner = inner
        self.config = config or LayerConfig()

    def trace(self, prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> list[Curve]:
        """The inner tracer's curves followed by their colour layers."""
        curves = self.inner.trace(prob, image, kind)
        if not curves or (self.config.skip_palette and kind is ScanKind.PALETTE):
            return curves
        sampled = [self._sample(c, image) for c in curves]
        dominant = [s.own_bin() for s in sampled]
        trees: dict[int, list[cKDTree]] = {}
        for s, d in zip(sampled, dominant, strict=True):
            trees.setdefault(d, []).append(cKDTree(np.concatenate(s.points)))
        layers: list[Curve] = []
        for s, own in zip(sampled, dominant, strict=True):
            share = s.share()
            for b in range(N_BINS):
                if b == own or share[b] < self.config.min_share or (b == BLACK and not self.config.include_black):
                    continue
                layer = self._layer(s, b)
                if layer is None or self._covered(layer, trees.get(b, [])):
                    continue
                layers.append(layer)
                trees.setdefault(b, []).append(cKDTree(np.concatenate([_resample(q, 2.0) for q in layer.pieces])))
        return curves + layers

    def _sample(self, curve: Curve, image: ByteArray) -> _Sampled:
        cfg = self.config
        offsets = np.arange(-cfg.half_width, cfg.half_width + 1)
        points, present, column, centre = [], [], [], []
        by_distance = np.argsort(np.abs(offsets), kind="stable")
        for piece in curve.pieces:
            p = _resample(piece, cfg.step)
            rows = np.clip(np.rint(p[:, 1]).astype(np.int64), 0, image.shape[0] - 1)
            cols = np.clip(np.rint(p[:, 0]).astype(np.int64)[:, None] + offsets[None, :], 0, image.shape[1] - 1)
            bins = colour_bins(image[rows[:, None], cols], cfg)  # (n, 2w+1)
            onehot = bins[..., None] == np.arange(N_BINS)[None, None, :]  # (n, 2w+1, N_BINS)
            count = onehot.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_col = (onehot * cols[..., None]).sum(axis=1) / count
            points.append(p)
            present.append(count >= cfg.min_px)
            column.append(np.where(count > 0, mean_col, np.nan))
            ordered = bins[:, by_distance]
            first = np.argmax(ordered >= 0, axis=1)
            centre.append(
                np.where(ordered[np.arange(len(ordered)), first] >= 0, ordered[np.arange(len(ordered)), first], -1)
            )
        return _Sampled(points, present, column, centre)

    def _layer(self, s: _Sampled, b: int) -> Curve | None:
        cfg = self.config
        pieces: list[FloatArray] = []
        length = 0.0
        for p, pres, col in zip(s.points, s.present, s.column, strict=True):
            for a, z in _runs(pres[:, b], cfg.max_gap, cfg.min_run):
                xs = col[a:z, b]
                ok = ~np.isnan(xs)
                xs = np.interp(np.arange(z - a), np.flatnonzero(ok), xs[ok])
                piece = np.column_stack([xs, p[a:z, 1]])
                length += (z - a) * cfg.step
                pieces.append(approximate_polygon(piece, cfg.simplify_tol))
        if length < cfg.min_length or not pieces:
            return None
        return Curve.from_pieces(pieces)

    @staticmethod
    def _covered(layer: Curve, trees: list[cKDTree]) -> bool:
        """Whether most of the layer lies within 4 px of an existing curve or layer of its colour."""
        pts = np.concatenate([_resample(p, 2.0) for p in layer.pieces])
        for tree in trees:
            d, _ = tree.query(pts, distance_upper_bound=COVERED_PX + 1e-9)
            if np.isfinite(d).mean() >= 0.5:
                return True
        return False
