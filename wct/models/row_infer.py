"""RowNet over a whole scan: the tiling's crops in batches (optionally also flipped), slot tracks kept where present."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from wct.domain.rows import RowTiling
from wct.domain.types import ByteArray, Float32Array
from wct.models.row_decode import merge_flipped, slot_tracks, tracks_from_probs, unflip
from wct.models.row_targets import cut_crop
from wct.models.rownet import as_input


@torch.no_grad()
def predict_tracks(
    model: nn.Module,
    image: ByteArray,
    device: str,
    batch: int = 8,
    keep_presence: float = 0.3,
    keep_rows: int = 4,
    flip: bool = False,
) -> tuple[RowTiling, list[tuple[Float32Array, Float32Array]]]:
    """Slot tracks of every crop of a scan.

    Args:
        model: RowNet in eval mode, on ``device``.
        image: ``(H, W, 3)`` uint8 RGB scan.
        device: Torch device string.
        batch: Crops per forward pass.
        keep_presence: A slot is kept when its presence reaches this on at least ``keep_rows`` rows.
        keep_rows: See ``keep_presence``.
        flip: Also run every crop flipped left to right and average matched slots (``merge_flipped``).

    Returns:
        The tiling and, per crop, ``(x_bins, presence)`` float32 arrays ``(k, R)`` of its kept slots.
    """
    tiling = RowTiling(image.shape[1], image.shape[0])
    crops = tiling.crops()
    out: list[tuple[Float32Array, Float32Array]] = []
    use_amp = device.startswith("cuda")
    for a in range(0, len(crops), batch):
        x = np.stack([cut_crop(image, c) for c in crops[a : a + batch]])
        xt = as_input(x, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xt)
            flipped = model(xt.flip(3).contiguous()) if flip else None
        for i in range(len(x)):
            if flipped is None:
                bins, presence = slot_tracks(logits[i])
            else:
                bins, presence = tracks_from_probs(merge_flipped(logits[i], unflip(flipped[i])))
            keep = (presence >= keep_presence).sum(axis=1) >= keep_rows
            out.append((bins[keep], presence[keep]))
    return tiling, out
