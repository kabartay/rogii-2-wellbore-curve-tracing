"""The per-curve scorer as a gradient-boosted classifier, and the curve feature table over scans and maps.

The classifier is trained by ``scripts/analysis/curve_classifier.py`` on a b12 run (each curve weighted by the
1,600-row windows in which the metric pairs it and leaves it unpaired) and pickled under ``runs/models/`` (local,
derived from the competition data, never committed).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from wct.application.ports import CurveScorer, CurveTable, ImageSource, ProbabilitySource
from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.types import FloatArray
from wct.tracing.curve_features import FEATURE_NAMES, curve_features

MODEL_SETTINGS: dict[str, Any] = {"max_iter": 300, "learning_rate": 0.05, "random_state": 0}


class BoostedCurveScorer(CurveScorer):
    """Histogram gradient boosting over a named feature set (``FEATURE_NAMES`` for the mask pipeline's curves).

    Args:
        model: The fitted classifier.
        feature_names: The columns it was fitted on.
        expected: The columns the caller's table produces; must equal ``feature_names``.

    Raises:
        ConfigurationError: If the model was fitted on other columns than the table produces.
    """

    def __init__(
        self,
        model: HistGradientBoostingClassifier,
        feature_names: tuple[str, ...],
        expected: tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        if feature_names != expected:
            raise ConfigurationError(f"model features {feature_names} differ from the table's {expected}")
        self.model = model
        self.feature_names = feature_names

    @classmethod
    def train(
        cls, features: FloatArray, windows: FloatArray, names: tuple[str, ...] = FEATURE_NAMES
    ) -> BoostedCurveScorer:
        """Fits on curves weighted by their paired and unpaired windows.

        Args:
            features: ``(n, len(names))`` features.
            windows: ``(n, 2)`` paired and unpaired 1,600-row windows of every curve.
            names: The feature columns.

        Returns:
            The fitted scorer.

        Raises:
            ConfigurationError: If ``features`` has another number of columns than ``names``.
        """
        if features.shape[1] != len(names):
            raise ConfigurationError(f"{features.shape[1]} feature columns for {len(names)} names")
        x = np.vstack([features, features])
        y = np.concatenate([np.ones(len(features)), np.zeros(len(features))])
        w = np.concatenate([windows[:, 0], windows[:, 1]])
        keep = w > 0
        model = HistGradientBoostingClassifier(**MODEL_SETTINGS)
        model.fit(x[keep], y[keep], sample_weight=w[keep])
        return cls(model, names, names)

    def chance_paired(self, features: FloatArray) -> FloatArray:
        """Chance of the paired class for every row."""
        out: FloatArray = self.model.predict_proba(features)[:, 1]
        return out

    def save(self, path: Path) -> None:
        """Pickles the model and its feature names."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"model": self.model, "features": self.feature_names}, f)

    @classmethod
    def load(cls, path: Path, expected: tuple[str, ...] = FEATURE_NAMES) -> BoostedCurveScorer:
        """Loads a model written by ``save`` (our own file: pickle is acceptable here).

        Args:
            path: The pickle.
            expected: The columns the caller's table produces.

        Raises:
            ConfigurationError: If the file is missing or was trained on other features.
        """
        if not path.exists():
            raise ConfigurationError(f"curve model {path} not found (train it with curve_classifier.py)")
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(data["model"], tuple(data["features"]), expected)


class ScanCurveTable(CurveTable):
    """Features from the well's scan and probability map."""

    feature_names = FEATURE_NAMES

    def __init__(self, images: ImageSource, probabilities: ProbabilitySource) -> None:
        self.images = images
        self.probabilities = probabilities

    def features(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """``curve_features`` of the well's curves."""
        return curve_features(
            curves, self.probabilities.probability(well_id), self.images.image(well_id), self.images.kind(well_id)
        )
