"""Competition files inside a Kaggle kernel: the hosts' datasets mounted under ``/kaggle/input``."""

from __future__ import annotations

import os
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from PIL import Image

from wct.domain.curves import parse_curves
from wct.domain.errors import DataNotFoundError
from wct.domain.scan import ScanKind
from wct.domain.types import BoolArray, ByteArray, Float32Array
from wct.domain.zone import Zone
from wct.models.crops import CropConfig, sample_crops, zone_mask
from wct.models.row_targets import RowCropConfig, sample_row_crops

Image.MAX_IMAGE_PIXELS = None


def find(name: str, root: str = "/kaggle/input") -> Path:
    """Path of a file or folder anywhere under the input mount (at most four levels deep).

    Raises:
        DataNotFoundError: If it is not there.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        if name in dirnames or name in filenames:
            return Path(dirpath) / name
        if dirpath[len(root) :].count(os.sep) > 3:
            dirnames[:] = []
    raise DataNotFoundError(f"{name} not found under {root}")


def read_rgb(path: Path) -> ByteArray:
    """RGB scan (alpha dropped)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


@dataclass(frozen=True)
class StoredScans:
    """How the scans of some wells are stored, read from the file headers.

    Attributes:
        flat: Wells with a palette or bilevel scan.
        colour: Wells with an RGB or RGBA scan.
        palettes: ``(n, 3)`` uint8 colour table of every palette scan with at most ``MAX_COLOURS`` colours.
    """

    MAX_COLOURS: ClassVar[int] = 64  # larger tables list colours the scan does not use

    flat: frozenset[str] = frozenset()
    colour: frozenset[str] = frozenset()
    palettes: tuple[ByteArray, ...] = ()

    @classmethod
    def read(cls, scans: Mapping[str, Path]) -> StoredScans:
        """Opens the scans of ``{well id: file}`` without decoding them."""
        kinds: dict[str, ScanKind] = {}
        palettes: list[ByteArray] = []
        for well_id, path in scans.items():
            with Image.open(path) as im:
                kinds[well_id] = ScanKind.from_mode(im.mode)
                table = im.getpalette() if im.mode == "P" else None
            if table:
                colours = np.unique(np.array(table, dtype=np.uint8).reshape(-1, 3), axis=0)
                palettes += [colours] if len(colours) <= cls.MAX_COLOURS else []
        flat = frozenset(w for w, k in kinds.items() if k in (ScanKind.PALETTE, ScanKind.BILEVEL))
        colour = frozenset(w for w, k in kinds.items() if k in (ScanKind.RGB, ScanKind.RGBA))
        return cls(flat, colour, tuple(palettes))


def read_mask(path: Path) -> BoolArray:
    """Annotation mask as booleans."""
    with Image.open(path) as im:
        return np.asarray(im) > 0


def train_zones(batches: tuple[str, ...], root: str) -> dict[str, tuple[str, str]]:
    """Batch and zone JSON of every training well of the batches."""
    out: dict[str, tuple[str, str]] = {}
    for batch in batches:
        frame = pd.read_csv(find(f"train_curves_{batch}.csv", root), usecols=["id", "zone"], dtype={"id": str})
        out.update({w: (batch, z) for w, z in zip(frame["id"], frame["zone"], strict=True)})
    return out


def crops_of_well(args: tuple[str, str, str, CropConfig, int, str]) -> tuple[ByteArray, ByteArray]:
    """Crops of one training well; a worker task (seeded by the well id, so the result is order-independent)."""
    well_id, batch, zone_json, cfg, seed, root = args
    image = read_rgb(find(f"train_images_{batch}", root) / f"{well_id}.tif")
    mask = read_mask(find(f"train_masks_{batch}", root) / f"{well_id}.png")
    zone = zone_mask(Zone.parse(zone_json, well_id).rects, *mask.shape)
    rng = np.random.default_rng([seed, zlib.crc32(well_id.encode())])
    return sample_crops(image, mask, zone, rng, cfg)


def train_rows(batches: tuple[str, ...], root: str, keep: set[str] | None = None) -> dict[str, tuple[str, str, str]]:
    """Batch, curves JSON and zone JSON of the training wells of the batches (RowNet needs the curves).

    Args:
        batches: Training batches, e.g. ``("b01", "b02")``.
        root: Where the datasets are mounted.
        keep: Only these wells (the curve cells are large: about 0.4 GB per batch); None keeps all.

    Returns:
        ``{well id: (batch, curves JSON, zone JSON)}``.
    """
    out: dict[str, tuple[str, str, str]] = {}
    for batch in batches:
        frame = pd.read_csv(
            find(f"train_curves_{batch}.csv", root), usecols=["id", "curves", "zone"], dtype={"id": str}
        )
        if keep is not None:
            frame = frame[frame["id"].isin(keep)]
        out.update({w: (batch, c, z) for w, c, z in zip(frame["id"], frame["curves"], frame["zone"], strict=True)})
    return out


def row_crops_of_well(
    args: tuple[str, str, str, str, RowCropConfig, int, str],
) -> tuple[ByteArray, Float32Array, BoolArray]:
    """RowNet crops of one training well; a worker task (seeded by the well id, so the result is order-independent)."""
    well_id, batch, curves_json, zone_json, cfg, seed, root = args
    image = read_rgb(find(f"train_images_{batch}", root) / f"{well_id}.tif")
    curves = parse_curves(curves_json, well_id)
    rects = Zone.parse(zone_json, well_id).rects
    rng = np.random.default_rng([seed, zlib.crc32(well_id.encode())])
    return sample_row_crops(image, curves, rects, rng, cfg)
