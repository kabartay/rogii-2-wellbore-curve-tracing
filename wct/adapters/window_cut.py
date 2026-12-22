"""Per-window cut of kept curves by a boosted part classifier (IDEAS K2b, OpenSpec ``window-selection``, DESIGN D34)."""

from __future__ import annotations

import numpy as np

from wct.adapters.curve_model import BoostedCurveScorer
from wct.application.ports import WindowCut
from wct.domain.curves import SCORE_WINDOW, Curve
from wct.domain.errors import ConfigurationError
from wct.domain.types import FloatArray
from wct.tracing.window_features import WINDOW_FEATURE_NAMES, WindowParts, cut_curves, window_parts


class BoostedWindowCut(WindowCut):
    """Keeps a curve's part in a window when the part classifier's chance reaches the threshold.

    The classifier's columns are the curve table's, then ``WINDOW_FEATURE_NAMES``
    (``scripts/analysis/window_classifier.py`` trains and saves it).

    Args:
        scorer: The part classifier.
        threshold: Smallest kept part chance.
        window: Window height in rows (the metric's).

    Raises:
        ConfigurationError: If the threshold is outside [0, 1] or the scorer was not trained on window features.
    """

    def __init__(self, scorer: BoostedCurveScorer, threshold: float, window: float = SCORE_WINDOW) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ConfigurationError(f"window threshold {threshold} is outside [0, 1]")
        if scorer.feature_names[-len(WINDOW_FEATURE_NAMES) :] != WINDOW_FEATURE_NAMES:
            raise ConfigurationError("the window model was not trained on the window features")
        self.scorer = scorer
        self.threshold = threshold
        self.window = window

    def part_chances(
        self, curves: list[Curve], chances: FloatArray, features: FloatArray
    ) -> tuple[WindowParts, FloatArray]:
        """The curves' window parts and the part classifier's chance of each being paired.

        Args:
            curves: A well's kept curves.
            chances: Their chances of being paired (the curve classifier's).
            features: Their rows of the curve table.
        """
        parts = window_parts(curves, chances, self.window)
        if len(parts.curve) == 0:
            return parts, np.zeros(0)
        return parts, self.scorer.chance_paired(np.hstack([features[parts.curve], parts.features]))

    def cut(self, curves: list[Curve], chances: FloatArray, features: FloatArray) -> list[Curve]:
        """The curves cut down to their windows whose part chance reaches the threshold."""
        parts, q = self.part_chances(curves, chances, features)
        if len(parts.curve) == 0:
            return []
        return cut_curves(curves, parts, q, self.threshold, self.window)
