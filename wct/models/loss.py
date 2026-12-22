"""Training loss: weighted binary cross-entropy plus soft Dice, both over labelled pixels only."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from wct.models.crops import IGNORE


def curve_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float = 4.0) -> torch.Tensor:
    """Loss of a batch.

    Args:
        logits: ``(N, 1, H, W)`` network output.
        labels: ``(N, H, W)`` uint8 labels (0, 1 or ``IGNORE``).
        pos_weight: Weight of curve pixels in the cross-entropy (curve pixels are rare).

    Returns:
        Scalar loss.
    """
    logits = logits.float()[:, 0]
    valid = (labels != IGNORE).float()
    target = (labels == 1).float()
    weight = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * valid
    inter = (p * target).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + (target * valid).sum((1, 2)) + 1)
    return bce + dice.mean()
