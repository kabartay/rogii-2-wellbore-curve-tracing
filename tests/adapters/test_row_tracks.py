"""RowNet curve features found by re-decoding a well's tracks (wct.adapters.row_tracks), on synthetic tracks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wct.adapters.curve_model import BoostedCurveScorer, ScanCurveTable
from wct.adapters.curve_tables import UnionCurveTable, curve_table_from_settings, twin_cover_from_settings
from wct.adapters.row_tracks import (
    X_SCALE,
    RowSources,
    RowTrackTable,
    row_sources_from_settings,
    row_table_from_settings,
)
from wct.application.ports import CurveTable
from wct.application.selection import JoinedCurveTable
from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.domain.errors import ConfigurationError
from wct.domain.rows import RowTiling
from wct.tracing.curve_features import FEATURE_NAMES
from wct.tracing.row_features import ROW_FEATURE_NAMES
from wct.tracing.row_stitch import StitchConfig
from wct.tracing.union_features import MASK_SOURCE, SOURCE_INDEX_NAME, UNION_FEATURE_NAMES


def _write_tracks(folder: Path, well: str) -> RowTiling:
    """Two slots in one crop of a 1,024 x 400 px scan: a full line at x 50 and a short one at x 400."""
    tiling = RowTiling(scan_width=1024, scan_height=400)
    crop = tiling.crops()[0]
    r = crop.out_rows
    bins = crop.to_bins(np.array([50.0, 400.0]))
    x = np.stack([np.full(r, bins[0]), np.full(r, bins[1])])
    p = np.ones((2, r))
    p[1, 60:] = 0.0
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / f"{well}.npz",
        x=np.rint(x * X_SCALE).astype(np.uint16),
        p=np.rint(p * 255).astype(np.uint8),
        crop=np.zeros(2, np.int32),
        n_crops=np.array(1),
        size=np.array((1024, 400)),
    )
    return tiling


def test_features_follow_the_given_curves_through_their_encoding(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    table = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    decoded, scan_rows = table.decode("w1")
    assert len(decoded) == 2
    assert scan_rows > 0
    stored = parse_curves(encode_curves([c.curve for c in decoded]), "w1")
    f = table.features("w1", stored[::-1])
    rows = f[:, ROW_FEATURE_NAMES.index("row_rows")]
    assert rows[0] < rows[1]
    assert table.features("w1", []).shape == (0, len(ROW_FEATURE_NAMES))


def test_a_curve_from_elsewhere_is_refused(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    table = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    with pytest.raises(ConfigurationError):
        table.features("w1", [Curve.from_json([[700, 0], [700, 300]])])


def test_settings_of_a_rownet_run_rebuild_the_table(tmp_path: Path) -> None:
    settings = {"decoder": "rownet", "tracks": str(tmp_path), "presence": 0.4, "max_dx": 8.0, "min_rows": 6}
    table = row_table_from_settings(settings)
    assert table.config == StitchConfig(presence=0.4, max_dx=8.0)
    assert table.min_rows == 6
    with pytest.raises(ConfigurationError):
        row_table_from_settings({"tracer": "baseline"})


class _Ones(CurveTable):
    def features(self, well_id: str, curves: list[Curve]) -> np.ndarray:
        return np.ones((len(curves), 2))


def test_joined_table_and_a_scorer_on_its_columns(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    rows = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    decoded, _ = rows.decode("w1")
    curves = [c.curve for c in decoded]
    f = JoinedCurveTable(_Ones(), rows).features("w1", curves)
    assert f.shape == (2, 2 + len(ROW_FEATURE_NAMES))
    names = ("a", "b", *ROW_FEATURE_NAMES)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, len(names)))
    windows = np.column_stack([(x[:, 2] > 0) * 2.0, (x[:, 2] <= 0) * 2.0])
    scorer = BoostedCurveScorer.train(x, windows, names)
    path = tmp_path / "m.pkl"
    scorer.save(path)
    assert BoostedCurveScorer.load(path, names).chance_paired(f).shape == (2,)
    with pytest.raises(ConfigurationError):
        BoostedCurveScorer.load(path)
    with pytest.raises(ConfigurationError):
        BoostedCurveScorer.train(x[:, :3], windows, FEATURE_NAMES)
    with pytest.raises(ConfigurationError):
        JoinedCurveTable()


def test_lookup_marks_curves_from_elsewhere(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    table = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    decoded, _ = table.decode("w1")
    other = Curve.from_json([[700, 0], [700, 300]])
    _, rows = table.lookup("w1", [other, decoded[1].curve, decoded[0].curve])
    assert rows == [-1, 1, 0]


def test_union_table_leaves_decoder_features_missing_for_mask_curves(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    rows = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    decoded, _ = rows.decode("w1")
    twin = parse_curves(encode_curves([decoded[0].curve]), "w1")[0]
    mask = [Curve.from_json([[700, 0], [700, 300]])]
    f = UnionCurveTable(RowSources([rows])).features("w1", [*(c.curve for c in decoded), *mask])
    n = len(ROW_FEATURE_NAMES)
    assert f.shape == (3, n + len(UNION_FEATURE_NAMES))
    assert np.isfinite(f[:2, :n]).all()
    assert np.isnan(f[2, :n]).all()
    assert f[:, n].tolist() == [1.0, 1.0, 0.0]
    assert twin is not None


def test_tables_follow_the_runs_settings(tmp_path: Path) -> None:
    scan = ScanCurveTable(None, None)  # type: ignore[arg-type]
    rownet = {"decoder": "rownet", "tracks": str(tmp_path), "presence": 0.5, "max_dx": 6.0, "min_rows": 8}
    assert curve_table_from_settings({"tracer": "baseline"}, scan) == (scan, FEATURE_NAMES)
    _, names = curve_table_from_settings(rownet, scan)
    assert names == FEATURE_NAMES + ROW_FEATURE_NAMES
    _, names = curve_table_from_settings({"decoder": "union", "rownet": rownet, "parts": ["a", "b"]}, scan)
    assert names == FEATURE_NAMES + ROW_FEATURE_NAMES + UNION_FEATURE_NAMES
    three = {"decoder": "union", "rownet": rownet, "rownet_extra": [rownet], "parts": ["a", "b", "c"]}
    _, names = curve_table_from_settings(three, scan)
    assert names == FEATURE_NAMES + ROW_FEATURE_NAMES + UNION_FEATURE_NAMES + (SOURCE_INDEX_NAME,)
    with pytest.raises(ConfigurationError, match="unknown decoder"):
        curve_table_from_settings({"decoder": "other"}, scan)


def test_union_cover_uses_the_decoded_sources(tmp_path: Path) -> None:
    _write_tracks(tmp_path, "w1")
    rows = RowTrackTable(tmp_path, StitchConfig(), min_rows=8)
    decoded, _ = rows.decode("w1")
    full = decoded[0].curve if decoded[0].rows > decoded[1].rows else decoded[1].curve
    xs = full.pieces[0][:, 0]
    mask_twin = Curve.from_pieces([np.column_stack([xs + 1, full.pieces[0][:, 1]])])
    m = UnionCurveTable(RowSources([rows])).cover("w1", [full, mask_twin])
    assert m[0, 1] == m[1, 0] == 1.0
    settings = {"decoder": "rownet", "tracks": str(tmp_path), "presence": 0.5, "max_dx": 6.0, "min_rows": 8}
    assert isinstance(twin_cover_from_settings({"decoder": "union", "rownet": settings}), UnionCurveTable)
    with pytest.raises(ConfigurationError, match="union run"):
        twin_cover_from_settings(settings)


def test_two_decodings_each_curve_from_the_first_that_holds_it(tmp_path: Path) -> None:
    _write_tracks(tmp_path / "a", "w1")
    _write_tracks(tmp_path / "b", "w1")
    first = RowTrackTable(tmp_path / "a", StitchConfig(), min_rows=8)
    second = RowTrackTable(tmp_path / "b", StitchConfig(), min_rows=8)
    decoded, _ = first.decode("w1")
    mask = Curve.from_json([[700, 0], [700, 300]])
    curves = [decoded[0].curve, decoded[0].curve, mask, decoded[1].curve]
    sources = RowSources([first, second])
    match = sources.match("w1", curves)
    assert match.source().tolist() == [0, 1, MASK_SOURCE, 0]  # the same curve twice: one from each decoding
    table = UnionCurveTable(sources)
    f = table.features("w1", curves)
    n = len(ROW_FEATURE_NAMES)
    assert table.feature_names == ROW_FEATURE_NAMES + UNION_FEATURE_NAMES + (SOURCE_INDEX_NAME,)
    assert f.shape == (4, len(table.feature_names))
    assert f[:, -1].tolist() == [0.0, 1.0, -1.0, 0.0]
    assert f[:, n].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert table.cover("w1", curves)[0, 1] == 1.0  # twins across the two decodings
    assert table.rownet("w1", curves).tolist() == [True, True, False, True]
    presence = sources.presence_rows("w1", curves)
    assert presence[2] is None
    assert all(p is not None for k, p in enumerate(presence) if k != 2)


def test_sources_need_a_union_with_a_decoding(tmp_path: Path) -> None:
    rownet = {"decoder": "rownet", "tracks": str(tmp_path), "presence": 0.5, "max_dx": 6.0, "min_rows": 8}
    union = {"decoder": "union", "rownet": rownet, "rownet_extra": [rownet, rownet]}
    assert len(row_sources_from_settings(union).tables) == 3
    with pytest.raises(ConfigurationError, match="not a union"):
        row_sources_from_settings(rownet)
    with pytest.raises(ConfigurationError, match="at least one"):
        RowSources([])
