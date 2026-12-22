"""Per-window addition of dropped candidates after the window cut (IDEAS K3, OpenSpec ``window-add``, DESIGN D38).

The addition classifier (``scripts/analysis/window_add.py --labels new``) gives every part of a candidate the
selection dropped, in every depth window it reaches, the chance that it pairs an annotated curve the output leaves
unpaired. Its columns: the candidate's curve-table row, ``WINDOW_FEATURE_NAMES`` among the dropped candidates,
``EVIDENCE_FEATURE_NAMES``, ``DENSITY_FEATURE_NAMES`` over all candidates and ``RIVAL_FEATURE_NAMES`` against the
window cut's output parts.
"""

from __future__ import annotations

import numpy as np

from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.row_tracks import RowSources
from wct.adapters.window_cut import BoostedWindowCut
from wct.application.ports import ProbabilitySource, WindowAdd
from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.types import FloatArray
from wct.tracing.window_features import (
    DENSITY_FEATURE_NAMES,
    EVIDENCE_FEATURE_NAMES,
    RIVAL_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    OutputPart,
    density_features,
    evidence_features,
    rival_features,
    window_parts,
)

ADD_FEATURE_NAMES: tuple[str, ...] = (
    WINDOW_FEATURE_NAMES + EVIDENCE_FEATURE_NAMES + DENSITY_FEATURE_NAMES + RIVAL_FEATURE_NAMES
)


class BoostedWindowAdd(WindowAdd):
    """Adds a dropped candidate's part in a window when the addition classifier's chance reaches the threshold.

    Args:
        cut: The window cut whose output parts the additions are measured against.
        scorer: The addition classifier (curve-table columns, then ``ADD_FEATURE_NAMES``).
        threshold: Smallest added part chance.
        rows: The union run's RowNet decodings (presence along RowNet candidates).
        probabilities: The mask network's probability maps of the run's wells.

    Raises:
        ConfigurationError: If the threshold is outside [0, 1] or the scorer was not trained on the addition features.
    """

    def __init__(
        self,
        cut: BoostedWindowCut,
        scorer: BoostedCurveScorer,
        threshold: float,
        rows: RowSources,
        probabilities: ProbabilitySource,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ConfigurationError(f"addition threshold {threshold} is outside [0, 1]")
        if scorer.feature_names[-len(ADD_FEATURE_NAMES) :] != ADD_FEATURE_NAMES:
            raise ConfigurationError("the addition model was not trained on the addition features")
        self.cut = cut
        self.scorer = scorer
        self.threshold = threshold
        self.rows = rows
        self.probabilities = probabilities

    def output_parts(self, kept: list[Curve], chances: FloatArray, features: FloatArray) -> list[OutputPart]:
        """The window cut's output parts of the kept curves, with their part chances."""
        parts, q = self.cut.part_chances(kept, chances, features)
        split = [c.by_window(self.cut.window) for c in kept]
        return [
            OutputPart(int(k), split[int(i)][int(k)], float(c))
            for i, k, c in zip(parts.curve, parts.window, q, strict=True)
            if c >= self.cut.threshold
        ]

    def add(
        self,
        well_id: str,
        candidates: list[Curve],
        chances: FloatArray,
        features: FloatArray,
        kept: list[int],
        output: list[Curve],
    ) -> list[Curve]:
        """The output with every dropped candidate's parts at or above the threshold appended, in candidate order."""
        window = self.cut.window
        kept_set = set(kept)
        dropped_idx = [i for i in range(len(candidates)) if i not in kept_set]
        if not dropped_idx:
            return output
        dropped = [candidates[i] for i in dropped_idx]
        out_parts = self.output_parts([candidates[i] for i in kept], chances[kept], features[kept]) if kept else []
        parts = window_parts(dropped, chances[dropped_idx], window)
        if len(parts.curve) == 0:
            return output
        ev = evidence_features(
            dropped, parts, window, self.probabilities.probability(well_id), self.rows.presence_rows(well_id, dropped)
        )
        de = density_features(dropped, parts, window, candidates, chances, dropped_idx)
        rv = rival_features(dropped, parts, window, out_parts)
        x = np.hstack([features[dropped_idx][parts.curve], parts.features, ev, de, rv])
        q = self.scorer.chance_paired(x)
        added = []
        for i in np.unique(parts.curve[q >= self.threshold]):
            windows = set(parts.window[(parts.curve == i) & (q >= self.threshold)].tolist())
            part = dropped[int(i)].within_windows(windows, window)
            if part is not None:
                added.append(part)
        return output + added
