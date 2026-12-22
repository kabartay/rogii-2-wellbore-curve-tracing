"""Reads the slot tracks a RowNet kernel writes (``wct.kernel.run_rows``) for local decoding and curve features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wct.application.ports import CurveTable
from wct.domain.curves import Curve, encode_curves
from wct.domain.errors import ConfigurationError, DataNotFoundError
from wct.domain.rows import RowTiling
from wct.domain.types import Float32Array, FloatArray, IntArray
from wct.tracing.row_features import ROW_FEATURE_NAMES, row_curve_features
from wct.tracing.row_stitch import RowCurve, StitchConfig, stitch, strongest
from wct.tracing.union_features import MASK_SOURCE

X_SCALE = 64  # must match wct.kernel.run_rows.X_SCALE


def load_tracks(path: Path) -> tuple[RowTiling, list[tuple[Float32Array, Float32Array]]]:
    """The scan's tiling and, per crop, ``(x_bins, presence)`` float32 arrays of its kept slots.

    Raises:
        DataNotFoundError: If the file is missing.
    """
    if not path.exists():
        raise DataNotFoundError(f"RowNet tracks not found: {path}")
    z = np.load(path)
    width, height = (int(v) for v in z["size"])
    x = z["x"].astype(np.float32) / X_SCALE
    p = z["p"].astype(np.float32) / 255
    crop = z["crop"]
    tracks = [(x[crop == i], p[crop == i]) for i in range(int(z["n_crops"]))]
    return RowTiling(width, height), tracks


class RowTrackTable(CurveTable):
    """Decoder features of a well's RowNet curves, found by re-decoding the well's tracks (``row-classifier``).

    Decoding is deterministic, so the same tracks and settings give back the curves of the stored run; each given
    curve is found among them by its submission encoding (whole-pixel JSON).

    Args:
        folder: Folder of ``<id>.npz`` tracks.
        config: The settings the curves were decoded with.
        min_rows: The ``decode-rows --min-rows`` the curves were kept with.
    """

    feature_names = ROW_FEATURE_NAMES

    def __init__(self, folder: Path, config: StitchConfig, min_rows: int) -> None:
        self.folder = folder
        self.config = config
        self.min_rows = min_rows

    def decode(self, well_id: str) -> tuple[list[RowCurve], int]:
        """The well's decoded curves as ``decode-rows`` keeps them, and the scan's output rows."""
        tiling, tracks = load_tracks(self.folder / f"{well_id}.npz")
        decoded = [c for c in stitch(tiling, tracks, self.config) if c.rows >= self.min_rows]
        return strongest(decoded), len(tiling.global_rows(len(tracks)))

    def lookup(self, well_id: str, curves: list[Curve]) -> tuple[FloatArray, list[int]]:
        """The well's decoder feature table and, per given curve, its row in it (-1 if not a decoded curve).

        Twins with the same encoding are matched in order, so each decoded curve is used once.
        """
        decoded, scan_rows = self.decode(well_id)
        table = row_curve_features(decoded, scan_rows)
        index: dict[str, list[int]] = {}
        for k, rc in enumerate(decoded):
            index.setdefault(encode_curves([rc.curve]), []).append(k)
        rows = []
        for c in curves:
            hits = index.get(encode_curves([c]))
            rows.append(hits.pop(0) if hits else -1)
        return table, rows

    def presence_rows(self, well_id: str, curves: list[Curve]) -> list[tuple[FloatArray, FloatArray] | None]:
        """Per given curve, the native rows and presence of its present output rows (IDEAS K2c).

        Args:
            well_id: The well.
            curves: Its curves, RowNet or not (a union run's).

        Returns:
            ``(RowCurve.row_y, RowCurve.row_presence)`` per curve; None for a curve that is not a decoded one.
        """
        decoded, _ = self.decode(well_id)
        index: dict[str, list[int]] = {}
        for k, rc in enumerate(decoded):
            index.setdefault(encode_curves([rc.curve]), []).append(k)
        out: list[tuple[FloatArray, FloatArray] | None] = []
        for c in curves:
            hits = index.get(encode_curves([c]))
            if hits:
                rc = decoded[hits.pop(0)]
                out.append((rc.row_y, rc.row_presence))
            else:
                out.append(None)
        return out

    def features(self, well_id: str, curves: list[Curve]) -> FloatArray:
        """``row_curve_features`` of the given curves, in their order.

        Raises:
            ConfigurationError: If a curve is not among the well's decoded curves (other tracks or settings).
        """
        table, rows = self.lookup(well_id, curves)
        if -1 in rows:
            raise ConfigurationError(
                f"{well_id}: a curve is not among the curves decoded from {self.folder} with {self.config}, "
                f"min_rows {self.min_rows}"
            )
        out: FloatArray = table[rows] if rows else np.zeros((0, len(ROW_FEATURE_NAMES)))
        return out


def row_table_from_settings(settings: Mapping[str, Any]) -> RowTrackTable:
    """The ``RowTrackTable`` of a run stored by ``decode-rows`` (tracks, presence, max_dx, min_rows, smooth, max_step).

    Raises:
        ConfigurationError: If the settings are not those of a RowNet decoding.
    """
    if settings.get("decoder") != "rownet":
        raise ConfigurationError(f"run settings {dict(settings)} are not a RowNet decoding")
    config = StitchConfig(
        presence=float(settings["presence"]),
        max_dx=float(settings["max_dx"]),
        smooth=int(settings.get("smooth", 0)),
        max_step=float(settings.get("max_step", 0.0)),
    )
    return RowTrackTable(Path(settings["tracks"]), config, int(settings["min_rows"]))


@dataclass(frozen=True)
class RowMatch:
    """A well's curves matched against each RowNet decoding of a union (``RowSources.match``).

    Attributes:
        decoded: Per decoding, the well's decoded curves.
        tables: Per decoding, ``row_curve_features`` of those curves.
        hits: Per given curve, ``(decoding, row)``; ``(MASK_SOURCE, -1)`` for a curve no decoding holds.
    """

    decoded: tuple[list[RowCurve], ...]
    tables: tuple[FloatArray, ...]
    hits: tuple[tuple[int, int], ...]

    def source(self) -> IntArray:
        """Per curve, the index of the decoding that holds it, ``MASK_SOURCE`` for the others."""
        return np.array([k for k, _ in self.hits], dtype=np.int64)

    def features(self) -> FloatArray:
        """``(n, len(ROW_FEATURE_NAMES))`` decoder features per curve, NaN for curves no decoding holds."""
        out = np.full((len(self.hits), len(ROW_FEATURE_NAMES)), np.nan)
        for i, (k, row) in enumerate(self.hits):
            if k != MASK_SOURCE:
                out[i] = self.tables[k][row]
        return out

    def presence_rows(self) -> list[tuple[FloatArray, FloatArray] | None]:
        """Per curve, ``(RowCurve.row_y, RowCurve.row_presence)``; None for curves no decoding holds."""
        out: list[tuple[FloatArray, FloatArray] | None] = []
        for k, row in self.hits:
            rc = self.decoded[k][row] if k != MASK_SOURCE else None
            out.append(None if rc is None else (rc.row_y, rc.row_presence))
        return out


class RowSources:
    """The RowNet decodings of a union run, in source order (OpenSpec ``row-union``, ``three-source-union``).

    A curve belongs to the first decoding that holds it (by submission encoding, each decoded curve used once);
    with a single decoding this is ``RowTrackTable.lookup``'s matching.

    Args:
        tables: One ``RowTrackTable`` per RowNet decoding; at least one.

    Raises:
        ConfigurationError: If no decoding is given.
    """

    def __init__(self, tables: Sequence[RowTrackTable]) -> None:
        if not tables:
            raise ConfigurationError("a union needs at least one RowNet decoding")
        self.tables = tuple(tables)

    def match(self, well_id: str, curves: list[Curve]) -> RowMatch:
        """Each curve's decoding and row in it, with the decodings' curves and feature tables.

        Args:
            well_id: The well.
            curves: Its curves, from any source.

        Returns:
            The ``RowMatch`` of the curves, in their order.
        """
        decoded: list[list[RowCurve]] = []
        tables: list[FloatArray] = []
        indexes: list[dict[str, list[int]]] = []
        for table in self.tables:
            rcs, scan_rows = table.decode(well_id)
            decoded.append(rcs)
            tables.append(row_curve_features(rcs, scan_rows))
            index: dict[str, list[int]] = {}
            for k, rc in enumerate(rcs):
                index.setdefault(encode_curves([rc.curve]), []).append(k)
            indexes.append(index)
        hits: list[tuple[int, int]] = []
        for c in curves:
            key = encode_curves([c])
            hit = (MASK_SOURCE, -1)
            for k, index in enumerate(indexes):
                rows = index.get(key)
                if rows:
                    hit = (k, rows.pop(0))
                    break
            hits.append(hit)
        return RowMatch(tuple(decoded), tuple(tables), tuple(hits))

    def presence_rows(self, well_id: str, curves: list[Curve]) -> list[tuple[FloatArray, FloatArray] | None]:
        """Per given curve, the native rows and presence of its present output rows; None if no decoding holds it."""
        return self.match(well_id, curves).presence_rows()


def row_sources_from_settings(settings: Mapping[str, Any]) -> RowSources:
    """The RowNet decodings of a stored union run: ``rownet`` first, then any ``rownet_extra``, in order.

    Raises:
        ConfigurationError: If the run is not a union or a part is not a RowNet decoding.
    """
    if settings.get("decoder") != "union":
        raise ConfigurationError(f"run settings {dict(settings)} are not a union (python -m wct union-runs)")
    parts = [settings["rownet"], *settings.get("rownet_extra", [])]
    return RowSources([row_table_from_settings(part) for part in parts])
