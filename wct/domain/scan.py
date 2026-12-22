"""What kind of raster a scan was stored as, which decides whether its colours can be trusted.

Scans arrive as TIFF files of several modes. The tracer always sees ``(H, W, 3)`` RGB pixels, but palette scans
(a small indexed colour table) carry colour fringes that colour layers mistake for separate inks (DESIGN D18), and
bilevel scans carry no colour at all. The kind travels with the pixels so a tracer can act on it.
"""

from __future__ import annotations

from enum import Enum


class ScanKind(Enum):
    """Storage kind of a scan."""

    RGB = "rgb"
    RGBA = "rgba"
    PALETTE = "palette"
    BILEVEL = "bilevel"
    GREY = "grey"
    OTHER = "other"

    @classmethod
    def from_mode(cls, mode: str) -> ScanKind:
        """The kind of a Pillow image mode (``"RGB"``, ``"P"``, ``"1"``, ...); unknown modes are ``OTHER``."""
        return _MODES.get(mode, cls.OTHER)


_MODES = {
    "RGB": ScanKind.RGB,
    "RGBA": ScanKind.RGBA,
    "P": ScanKind.PALETTE,
    "PA": ScanKind.PALETTE,
    "1": ScanKind.BILEVEL,
    "L": ScanKind.GREY,
    "LA": ScanKind.GREY,
}
