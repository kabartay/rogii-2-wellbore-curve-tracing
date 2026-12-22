"""Curve feature tables of stored runs: mask, RowNet and union (D20, D23, OpenSpec ``row-union``).

``curve_table_from_settings`` is the one place that decides, from a run's stored settings, which features its
curves get; ``select-submit`` and ``scripts/analysis/curve_classifier.py`` both build their tables through it, so a
model is always applied to the columns it was trained on.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from wct.adapters.curve_model import ScanCurveTable
from wct.adapters.row_tracks import RowSources, row_sources_from_settings, row_table_from_settings
from wct.application.ports import CurveTable, TwinCover
from wct.application.selection import JoinedCurveTable
from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.domain.types import FloatArray
from wct.tracing.row_features import ROW_FEATURE_NAMES
from wct.tracing.union_features import (
    MASK_SOURCE,
    SOURCE_INDEX_NAME,
    UNION_FEATURE_NAMES,
    source_features,
    twin_cover,
)


class UnionCurveTable(CurveTable, TwinCover):
    """Decoder features (NaN for mask curves), then source features; also the cover between sources.

    With one RowNet decoding the columns are ``ROW_FEATURE_NAMES + UNION_FEATURE_NAMES``, as every union model so far
    was trained on; with several (OpenSpec ``three-source-union``) ``SOURCE_INDEX_NAME`` follows, so a model can tell
    the decodings apart.

    Args:
        rows: The union's RowNet decodings; a curve is a RowNet curve when one of them holds it.
    """

    def __init__(self, rows: RowSources) -> None:
        self.rows = rows
        extra = (SOURCE_INDEX_NAME,) if len(rows.tables) > 1 else ()
        self.feature_names = ROW_FEATURE_NAMES + UNION_FEATURE_NAMES + extra

    def features(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """Decoder and source features of the union curves, in their order."""
        match = self.rows.match(well_id, curves)
        source = match.source()
        parts = [match.features(), source_features(curves, source)]
        if len(self.rows.tables) > 1:
            parts.append(source.astype(np.float64)[:, None])
        out: FloatArray = np.hstack(parts)
        return out

    def rownet(self, well_id: str, curves: list[Curve]) -> np.ndarray:
        """True where the curve is held by one of the union's RowNet decodings."""
        out: np.ndarray = self.rows.match(well_id, curves).source() != MASK_SOURCE
        return out

    def cover(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """``twin_cover`` of the curves; every RowNet decoding and the mask pipeline is its own source."""
        return twin_cover(curves, self.rows.match(well_id, curves).source())


def curve_table_from_settings(settings: Mapping[str, Any], scan: ScanCurveTable) -> tuple[CurveTable, tuple[str, ...]]:
    """The feature table of a stored run's curves and its column names.

    Args:
        settings: The run's stored settings (``JsonRunStore.settings``).
        scan: Scan and map features of the run's wells.

    Returns:
        Mask runs: the scan table. RowNet runs (``decoder`` "rownet"): scan then decoder features. Union runs
        (``decoder`` "union", with the RowNet parts' settings under ``rownet`` and ``rownet_extra``): scan, decoder and
        source features.

    Raises:
        ConfigurationError: For an unknown decoder.
    """
    decoder = settings.get("decoder")
    if decoder is None:
        return scan, scan.feature_names
    if decoder == "rownet":
        rows = row_table_from_settings(settings)
        return JoinedCurveTable(scan, rows), scan.feature_names + rows.feature_names
    if decoder == "union":
        union = UnionCurveTable(row_sources_from_settings(settings))
        return JoinedCurveTable(scan, union), scan.feature_names + union.feature_names
    raise ConfigurationError(f"unknown decoder {decoder!r} in run settings")


def twin_cover_from_settings(settings: Mapping[str, Any]) -> TwinCover:
    """The cover between sources of a stored union run (``decoder`` "union").

    Raises:
        ConfigurationError: If the run is not a union.
    """
    if settings.get("decoder") != "union":
        raise ConfigurationError("twin suppression needs a union run (python -m wct union-runs)")
    return UnionCurveTable(row_sources_from_settings(settings))
