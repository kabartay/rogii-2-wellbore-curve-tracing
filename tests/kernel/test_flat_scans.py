"""Colour scans redrawn as palette or bilevel ones."""

import numpy as np
import pytest

from wct.domain.curves import Curve
from wct.domain.errors import ConfigurationError
from wct.kernel.flat_scans import FlatStyle, to_bilevel, to_palette
from wct.models.row_targets import RowCropConfig, sample_row_crops

COLOURS = np.array([[255, 255, 255], [0, 0, 0], [206, 90, 57]], dtype=np.uint8)


def _scan(height: int = 1200, width: int = 1700) -> np.ndarray:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[:, 400:404] = (220, 60, 40)
    image[:, 900:902] = (230, 230, 230)
    return image


def test_bilevel_keeps_ink_drops_faint_lines_and_leaves_two_colours() -> None:
    out = to_bilevel(_scan(), 200)
    assert out.shape == (1200, 1700, 3)
    assert set(np.unique(out)) == {0, 255}
    assert (out[:, 400:404] == 0).all()
    assert (out[:, 900:902] == 255).all()


def test_palette_uses_only_its_colours_and_never_widens() -> None:
    out = to_palette(_scan(), COLOURS, 900)
    assert out.shape == (635, 900, 3)
    assert {tuple(c) for c in np.unique(out.reshape(-1, 3), axis=0)} <= {tuple(c) for c in COLOURS}
    assert to_palette(_scan(width=600)[:, :600], COLOURS, 900).shape[1] == 600


@pytest.mark.parametrize("style", [FlatStyle(1.0, 0.0), FlatStyle(0.0, 1.0, (COLOURS,))])
def test_a_redrawn_crop_keeps_the_curve_where_its_target_is(style: FlatStyle) -> None:
    curve = Curve.from_pieces([[[402.0, 0.0], [402.0, 1199.0]]])
    rects = np.array([[0.0, 0.0, 1700.0, 1200.0]])
    cfg = RowCropConfig(per_well=2)
    images, targets, _ = sample_row_crops(_scan(), [curve], rects, np.random.default_rng(0), cfg, style)
    row = int(np.flatnonzero(np.isfinite(targets[0, 0]))[50])
    ink = 255 - images[0, 2 * row, :, 2].astype(float)
    centre = (ink[200:290] * np.arange(200, 290)).sum() / ink[200:290].sum()
    assert abs(centre / 2 - targets[0, 0, row]) < 1.0


def test_shares_decide_how_many_crops_are_redrawn() -> None:
    image = _scan(64, 64)
    image[:, 10] = 77
    rng = np.random.default_rng(0)
    style = FlatStyle(0.25, 0.25, (COLOURS,))
    kept = sum(style(image, rng) is image for _ in range(400))
    assert 160 < kept < 240


def test_bad_shares_and_missing_palettes_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="add up"):
        FlatStyle(0.7, 0.4, (COLOURS,))
    with pytest.raises(ConfigurationError, match="at least one palette scan"):
        FlatStyle(0.0, 0.2)
