"""Scans and masks from disk, and the probability sources built on them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from wct.adapters.layout import DataLayout
from wct.application.ports import ImageSource, ProbabilitySource
from wct.domain.errors import DataNotFoundError
from wct.domain.scan import ScanKind
from wct.domain.types import ByteArray

Image.MAX_IMAGE_PIXELS = None  # scans exceed 100,000 rows


class TiffImages(ImageSource):
    """RGB scans (the files are RGBA; alpha is dropped)."""

    def __init__(self, layout: DataLayout) -> None:
        self.layout = layout

    def image(self, well_id: str) -> ByteArray:
        """``(H, W, 3)`` uint8 RGB scan."""
        with Image.open(self.layout.image_path(well_id)) as im:
            return np.asarray(im.convert("RGB"))

    def kind(self, well_id: str) -> ScanKind:
        """The TIFF's storage kind, from its header only."""
        with Image.open(self.layout.image_path(well_id)) as im:
            return ScanKind.from_mode(im.mode)


class MaskProbabilities(ProbabilitySource):
    """The annotation mask as a probability map (255 on annotated curves): the oracle of a perfect network."""

    def __init__(self, layout: DataLayout) -> None:
        self.layout = layout

    @property
    def name(self) -> str:
        """``masks``."""
        return "masks"

    def probability(self, well_id: str) -> ByteArray:
        """``(H, W)`` uint8, 255 where the mask is set."""
        with Image.open(self.layout.mask_path(well_id)) as im:
            mask = np.asarray(im)
        return np.where(mask > 0, 255, 0).astype(np.uint8)


class PngProbabilities(ProbabilitySource):
    """Probability maps written by a kernel run: ``<folder>/<well id>.png``, uint8 0..255."""

    def __init__(self, folder: Path) -> None:
        if not folder.is_dir():
            raise DataNotFoundError(f"probability folder {folder} not found")
        self.folder = folder

    @property
    def name(self) -> str:
        """``probs:<kernel slug>/<folder name>``."""
        return f"probs:{self.folder.parent.name}/{self.folder.name}"

    def well_ids(self) -> set[str]:
        """Wells that have a map."""
        return {p.stem for p in self.folder.glob("*.png")}

    def probability(self, well_id: str) -> ByteArray:
        """``(H, W)`` uint8 map of the well.

        Raises:
            DataNotFoundError: If the well has no map.
        """
        path = self.folder / f"{well_id}.png"
        if not path.exists():
            raise DataNotFoundError(f"no probability map for well {well_id} in {self.folder}")
        with Image.open(path) as im:
            return np.asarray(im, dtype=np.uint8)
