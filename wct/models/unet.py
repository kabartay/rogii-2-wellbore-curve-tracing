"""A plain U-Net that marks curve pixels: double 3x3 conv blocks, max-pool down, bilinear up, skip connections."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """U-Net with one output logit per pixel.

    Args:
        channels: Feature channels per level, shallow to deep. ``(16, 32, 64, 128, 192)`` is the size of the host
            baseline's network (1.56 M parameters).
    """

    def __init__(self, channels: tuple[int, ...] = (16, 32, 64, 128, 192)) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            [_block(3, channels[0])] + [_block(channels[k], channels[k + 1]) for k in range(len(channels) - 1)]
        )
        self.decoders = nn.ModuleList(
            [_block(channels[k + 1] + channels[k], channels[k]) for k in range(len(channels) - 1)]
        )
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(N, 1, H, W)`` for RGB input ``(N, 3, H, W)`` scaled to 0..1."""
        x = (x - 0.5) / 0.5
        features = []
        for k, encoder in enumerate(self.encoders):
            x = encoder(x if k == 0 else F.max_pool2d(x, 2))
            features.append(x)
        x = features[-1]
        for k in range(len(self.decoders) - 1, -1, -1):
            x = F.interpolate(x, size=features[k].shape[-2:], mode="bilinear", align_corners=False)
            x = self.decoders[k](torch.cat([x, features[k]], dim=1))
        out: torch.Tensor = self.head(x)
        return out
