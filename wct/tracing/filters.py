"""Dropping whole predicted curves that are probably not annotated: short ones, and faint ones on the map.

On network maps most unpaired (spurious) curves are short and their mean probability is lower than that of
paired curves (DESIGN, "Network maps"). The filter wraps any tracer, so the inner tracer's runs stay valid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.scan import ScanKind
from wct.domain.tracer import Tracer
from wct.domain.types import ByteArray

SAMPLE_STEP_PX = 4.0


def curve_mean_probability(curve: Curve, prob: ByteArray, step: float = SAMPLE_STEP_PX) -> float:
    """Mean of the probability map along a curve, sampled about every ``step`` pixels on every piece.

    Args:
        curve: The curve, in pixel coordinates of ``prob``.
        prob: ``(H, W)`` uint8 probability map.
        step: Sampling distance along the segments, in pixels.

    Returns:
        The mean probability on the 0..255 scale (points outside the map are clipped to its border).
    """
    samples = []
    for piece in curve.pieces:
        if len(piece) == 1:
            samples.append(piece)
            continue
        seg = np.diff(piece, axis=0)
        counts = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / step).astype(np.int64))
        start = np.repeat(np.arange(len(seg)), counts)
        frac = np.concatenate([np.arange(n) / n for n in counts])
        samples.append(piece[start] + frac[:, None] * seg[start])
        samples.append(piece[-1:])
    pts = np.concatenate(samples)
    x = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, prob.shape[1] - 1)
    y = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, prob.shape[0] - 1)
    return float(prob[y, x].mean())


@dataclass(frozen=True)
class CurveFilterConfig:
    """Thresholds below which a whole curve is dropped.

    Attributes:
        min_length: Smallest total length of a kept curve, in pixels (gaps not counted).
        min_mean_prob: Smallest mean probability along a kept curve, 0..255.
    """

    min_length: float = 0.0
    min_mean_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.min_length < 0 or not 0 <= self.min_mean_prob <= 255:
            raise ConfigurationError(f"curve filter needs min_length >= 0 and 0 <= min_mean_prob <= 255, got {self}")


class FilteredTracer(Tracer):
    """Runs an inner tracer, then drops curves that are too short or too faint on the probability map."""

    def __init__(self, inner: Tracer, config: CurveFilterConfig) -> None:
        self.inner = inner
        self.config = config

    def trace(self, prob: ByteArray, image: ByteArray, kind: ScanKind = ScanKind.RGB) -> list[Curve]:
        """The inner tracer's curves that pass both thresholds, in their order."""
        return [
            c
            for c in self.inner.trace(prob, image, kind)
            if c.length >= self.config.min_length and curve_mean_probability(c, prob) >= self.config.min_mean_prob
        ]
