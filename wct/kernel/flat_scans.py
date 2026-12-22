"""Colour scans redrawn as palette or bilevel ones, for training (OpenSpec ``flat-scans``).

38% of the test scans are stored with about 24 colours or in black and white, against 13% of batch 12, and the
networks do worse on them (docs/FINDINGS.md F8). Redrawing colour scans gives more crops in those styles with exact
annotations. It works on native pixels, before a crop is scaled: scaling afterwards blurs them as it does real ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from wct.domain.errors import ConfigurationError
from wct.domain.types import ByteArray

BILEVEL_LEVELS = (180, 225)  # grey level below which ink turns black; at 200, 99% of the ink along b12's curves stays
PALETTE_WIDTHS = (860, 1010)  # pixels; real palette scans are narrow (median 909), colour scans are not (1,700)


def to_bilevel(image: ByteArray, level: int) -> ByteArray:
    """``image`` in black and white: pixels darker than ``level`` become black.

    Args:
        image: ``(H, W, 3)`` uint8 RGB pixels.
        level: Grey level in 1..255.
    """
    grey = np.asarray(Image.fromarray(image).convert("L"))
    return np.repeat(np.where(grey < level, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def to_palette(image: ByteArray, colours: ByteArray, width: int) -> ByteArray:
    """``image`` drawn with a few colours and error diffusion, which breaks faint lines into dots.

    Args:
        image: ``(H, W, 3)`` uint8 RGB pixels.
        colours: ``(n, 3)`` uint8 colours, at most 256.
        width: The image is first narrowed to this width, with its height in proportion; never widened.

    Returns:
        ``(h, w, 3)`` uint8 RGB pixels.
    """
    source = Image.fromarray(image)
    if width < source.width:
        size = (width, max(1, round(source.height * width / source.width)))
        source = source.resize(size, Image.Resampling.BOX)
    table = Image.new("P", (1, 1))
    table.putpalette(np.resize(colours, (256, 3)).astype(np.uint8).tobytes())
    drawn = source.quantize(palette=table, dither=Image.Dither.FLOYDSTEINBERG)
    return np.asarray(drawn.convert("RGB"))


@dataclass(frozen=True, eq=False)
class FlatStyle:
    """Redraws a share of the crops of colour scans.

    Attributes:
        bilevel: Share drawn in black and white.
        palette: Share drawn with the colours of one of ``palettes``.
        palettes: ``(n, 3)`` uint8 colour tables of real palette scans.
    """

    bilevel: float
    palette: float
    palettes: tuple[ByteArray, ...] = ()

    def __post_init__(self) -> None:
        if min(self.bilevel, self.palette) < 0 or self.bilevel + self.palette > 1:
            raise ConfigurationError(f"shares bilevel {self.bilevel} and palette {self.palette} must add up to 0..1")
        if self.palette and not self.palettes:
            raise ConfigurationError(f"palette share {self.palette} needs the colours of at least one palette scan")

    def __call__(self, image: ByteArray, rng: np.random.Generator) -> ByteArray:
        """``image`` (``(H, W, 3)`` uint8) in a style drawn at random; unchanged for the remaining share."""
        draw = rng.random()
        if draw < self.bilevel:
            return to_bilevel(image, int(rng.integers(*BILEVEL_LEVELS)))
        if draw < self.bilevel + self.palette:
            colours = self.palettes[int(rng.integers(len(self.palettes)))]
            return to_palette(image, colours, int(rng.integers(*PALETTE_WIDTHS)))
        return image
