"""Training crops: square windows of a scan with their curve labels, sampled inside the evaluation zone.

Labels: 1 = annotated curve, 0 = background, ``IGNORE`` = outside the zone. Outside the zone real curves exist but
are not annotated, so they must not be taught as background.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wct.domain.types import BoolArray, ByteArray, FloatArray

IGNORE = 255


@dataclass(frozen=True)
class CropConfig:
    """How crops are cut from one well.

    Attributes:
        size: Crop side in pixels.
        per_well: Crops per well.
        positive: Of those, crops centred near an annotated curve pixel; the rest are uniform inside the zone.
        margin: Smallest distance of the chosen curve pixel from the crop border.
        zone_only: Mark pixels outside the zone as ``IGNORE`` (otherwise they are background).
    """

    size: int = 256
    per_well: int = 32
    positive: int = 24
    margin: int = 32
    zone_only: bool = True


def zone_mask(rects: FloatArray, height: int, width: int) -> BoolArray:
    """Boolean ``(H, W)`` map of the zone rectangles (bounds inclusive, clipped to the image)."""
    inside = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in rects:
        r0, r1 = max(0, int(np.ceil(y0))), min(height, int(np.floor(y1)) + 1)
        c0, c1 = max(0, int(np.ceil(x0))), min(width, int(np.floor(x1)) + 1)
        if r1 > r0 and c1 > c0:
            inside[r0:r1, c0:c1] = True
    return inside


def sample_crops(
    image: ByteArray, mask: BoolArray, zone: BoolArray, rng: np.random.Generator, cfg: CropConfig
) -> tuple[ByteArray, ByteArray]:
    """Cuts the crops of one well.

    Args:
        image: ``(H, W, 3)`` RGB scan.
        mask: ``(H, W)`` annotated curve pixels.
        zone: ``(H, W)`` evaluation zone.
        rng: Random generator (seeded per well by the caller).
        cfg: Crop settings.

    Returns:
        ``(n, S, S, 3)`` uint8 images (white padding) and ``(n, S, S)`` uint8 labels (``IGNORE`` padding).
    """
    s = cfg.size
    height, width = mask.shape
    images = np.full((cfg.per_well, s, s, 3), 255, np.uint8)
    labels = np.full((cfg.per_well, s, s), IGNORE, np.uint8)
    curve_ys, curve_xs = np.nonzero(mask)
    zone_ys, zone_xs = np.nonzero(zone[:: s // 4, :: s // 4])
    zone_ys, zone_xs = zone_ys * (s // 4), zone_xs * (s // 4)
    if len(curve_ys) == 0 and len(zone_ys) == 0:
        return images[:0], labels[:0]
    for t in range(cfg.per_well):
        if (t < cfg.positive and len(curve_ys)) or not len(zone_ys):
            j = int(rng.integers(len(curve_ys)))
            y0 = int(curve_ys[j]) - int(rng.integers(cfg.margin, s - cfg.margin))
            x0 = int(curve_xs[j]) - int(rng.integers(cfg.margin, s - cfg.margin))
        else:
            j = int(rng.integers(len(zone_ys)))
            y0 = int(zone_ys[j]) - int(rng.integers(0, s))
            x0 = int(zone_xs[j]) - int(rng.integers(0, s))
        y0 = max(0, min(y0, height - s)) if height >= s else 0
        x0 = max(0, min(x0, width - s)) if width >= s else 0
        h, w = min(s, height - y0), min(s, width - x0)
        images[t, :h, :w] = image[y0 : y0 + h, x0 : x0 + w]
        label = mask[y0 : y0 + h, x0 : x0 + w].astype(np.uint8)
        if cfg.zone_only:
            label[~zone[y0 : y0 + h, x0 : x0 + w]] = IGNORE
        labels[t, :h, :w] = label
    return images, labels
