"""Tiled inference over a whole scan: overlapping tiles, only each tile's centre kept."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from wct.domain.types import ByteArray


@torch.no_grad()
def predict_probability(
    model: nn.Module, image: ByteArray, device: str, tile: int = 1024, overlap: int = 32, batch: int = 4
) -> ByteArray:
    """Curve probability of every pixel.

    Args:
        model: Network in eval mode on ``device``.
        image: ``(H, W, 3)`` uint8 RGB scan.
        device: Torch device string.
        tile: Side of the kept centre of each tile.
        overlap: Context added on every side of a tile and discarded after prediction.
        batch: Tiles per forward pass.

    Returns:
        ``(H, W)`` uint8 probability scaled to 0..255.
    """
    height, width, _ = image.shape
    out = np.zeros((height, width), np.uint8)
    side = tile + 2 * overlap
    origins = [(y, x) for y in range(0, height, tile) for x in range(0, width, tile)]
    use_amp = device.startswith("cuda")
    for b in range(0, len(origins), batch):
        chosen = origins[b : b + batch]
        stack = np.full((len(chosen), side, side, 3), 255, np.uint8)
        offsets = []
        for j, (y, x) in enumerate(chosen):
            y0, x0 = max(0, y - overlap), max(0, x - overlap)
            crop = image[y0 : min(height, y + tile + overlap), x0 : min(width, x + tile + overlap)]
            stack[j, : crop.shape[0], : crop.shape[1]] = crop
            offsets.append((y - y0, x - x0))
        t = torch.from_numpy(stack).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            p = torch.sigmoid(model(t).float())
        probs = (p * 255).round().byte().cpu().numpy()[:, 0]
        for j, (y, x) in enumerate(chosen):
            h, w = min(tile, height - y), min(tile, width - x)
            oy, ox = offsets[j]
            out[y : y + h, x : x + w] = probs[j, oy : oy + h, ox : ox + w]
    return out
