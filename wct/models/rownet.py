"""RowNet: a per-row curve detector with a fixed number of curve slots (IDEAS N4).

A U-Net trunk gives pixel features at stride 2 and a coarse feature map at stride 16. ``slots`` learned queries
attend to the coarse map through a small transformer decoder; each refined slot embedding then scores every pixel
feature (dot product), which gives, for every output row, logits over the row's column bins. A last logit per slot
and row says "absent", from the slot embedding and the row's pooled features. A softmax over the bins plus absent
is the slot's belief about where its curve crosses that row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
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


def _mlp(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(c_in, c_in), nn.ReLU(inplace=True), nn.Linear(c_in, c_out))


def _sine_positions(height: int, width: int, dim: int, device: torch.device) -> torch.Tensor:
    """``(height * width, dim)`` 2-D sine position codes (half the channels for y, half for x)."""
    quarter = dim // 4
    freq = torch.exp(torch.arange(quarter, device=device) * (-math.log(10000.0) / max(quarter - 1, 1)))
    y = torch.arange(height, device=device, dtype=torch.float32)[:, None] * freq[None]
    x = torch.arange(width, device=device, dtype=torch.float32)[:, None] * freq[None]
    py = torch.cat([y.sin(), y.cos()], dim=1)[:, None, :].expand(height, width, 2 * quarter)
    px = torch.cat([x.sin(), x.cos()], dim=1)[None, :, :].expand(height, width, 2 * quarter)
    return torch.cat([py, px], dim=2).reshape(height * width, 4 * quarter)


def as_input(crops: np.ndarray, device: str) -> torch.Tensor:
    """RowNet input from ``(N, H, W, 3)`` uint8 crops: contiguous ``(N, 3, H, W)`` float32 in 0..1 on ``device``.

    A plain ``permute`` leaves a channels-last view with 3 channels; on 512 x 1,024 crops cuDNN (benchmark mode, fp16)
    then picked a kernel that failed with "misaligned address" on Kaggle's T4s (wct-rows-v1, 2026-12-06).
    """
    x = torch.from_numpy(np.ascontiguousarray(crops)).to(device)
    return x.permute(0, 3, 1, 2).contiguous().float() / 255


def slot_logits(
    slot_pixel: torch.Tensor, slot_absent: torch.Tensor, pixels: torch.Tensor, absent_bias: torch.Tensor
) -> torch.Tensor:
    """Every slot's per-row logits from its embeddings and the pixel features.

    Args:
        slot_pixel: ``(N, K, P)`` embeddings scored against the pixels.
        slot_absent: ``(N, K, 2P)`` embeddings scored against each row's pooled pixels.
        pixels: ``(N, P, R, C)`` pixel features.
        absent_bias: ``(1,)`` bias of the absent logit.

    Returns:
        ``(N, K, R, C + 1)`` logits, the last entry of a row being "absent".
    """
    scale = 1.0 / math.sqrt(pixels.shape[1])
    columns = torch.einsum("nkp,nprc->nkrc", slot_pixel, pixels) * scale
    rows = torch.cat([pixels.mean(dim=3), pixels.amax(dim=3)], dim=1)  # (N, 2P, R)
    absent = torch.einsum("nkp,npr->nkr", slot_absent, rows) * scale + absent_bias
    return torch.cat([columns, absent[..., None]], dim=3)


@dataclass(frozen=True)
class RowModelConfig:
    """RowNet's size (the defaults are the network ``rows_v1`` trained).

    Attributes:
        channels: Trunk feature channels per level (strides 1, 2, 4, 8, 16); with ``encoder``, the decoder's widths
            at strides 2, 4, 8 and 16.
        slots: Number of curve slots; must equal the crops' ``max_curves``.
        dim: Width of the slot embeddings and the transformer.
        pixel_dim: Width of the pixel embeddings the slots score.
        layers: Transformer decoder layers.
        encoder: timm model name of a pretrained trunk (``wct.models.rownet_encoder``); empty: RowNet's own trunk.
    """

    channels: tuple[int, ...] = (16, 32, 64, 128, 192)
    slots: int = 32
    dim: int = 128
    pixel_dim: int = 64
    layers: int = 3
    encoder: str = ""

    def build(self, pretrained: bool = False) -> nn.Module:
        """A freshly initialised network of this size.

        Args:
            pretrained: Download the encoder's published weights (only with ``encoder``; needs internet).
        """
        if self.encoder:
            from wct.models.rownet_encoder import EncoderRowNet

            return EncoderRowNet(
                self.encoder, self.channels, self.slots, self.dim, self.pixel_dim, self.layers, pretrained
            )
        return RowNet(self.channels, self.slots, self.dim, self.pixel_dim, self.layers)


class RowNet(nn.Module):
    """Curve slots over a scaled scan crop.

    Args:
        channels: Trunk feature channels per level (strides 1, 2, 4, 8, 16).
        slots: Number of curve slots (a crop holds at most 22 annotated curves in b12/val60 measurements).
        dim: Width of the slot embeddings and the transformer.
        pixel_dim: Width of the pixel embeddings the slots score.
        layers: Transformer decoder layers.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (16, 32, 64, 128, 192),
        slots: int = 32,
        dim: int = 128,
        pixel_dim: int = 64,
        layers: int = 3,
    ) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            [_block(3, channels[0])] + [_block(channels[k], channels[k + 1]) for k in range(len(channels) - 1)]
        )
        # Decoders up to level 1 (stride 2): decoders[k] merges level k+1 into level k, for k >= 1.
        self.decoders = nn.ModuleList(
            [_block(channels[k + 1] + channels[k], channels[k]) for k in range(1, len(channels) - 1)]
        )
        self.pixel = nn.Conv2d(channels[1], pixel_dim, 1)
        self.tokens = nn.Linear(channels[-1], dim)
        self.queries = nn.Embedding(slots, dim)
        layer = nn.TransformerDecoderLayer(dim, 8, 2 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.slot_pixel = _mlp(dim, pixel_dim)
        self.slot_absent = _mlp(dim, 2 * pixel_dim)
        self.absent_bias = nn.Parameter(torch.zeros(1))
        self.pixel_dim = pixel_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(N, slots, H / 2, W / 2 + 1)`` for RGB input ``(N, 3, H, W)`` scaled to 0..1.

        The last entry of each row is the "absent" logit; the others are the row's column bins.
        """
        x = (x - 0.5) / 0.5
        features = []
        for k, encoder in enumerate(self.encoders):
            x = encoder(x if k == 0 else F.max_pool2d(x, 2))
            features.append(x)
        deep = features[-1]
        y = deep
        for k in range(len(features) - 2, 0, -1):
            y = F.interpolate(y, size=features[k].shape[-2:], mode="bilinear", align_corners=False)
            y = self.decoders[k - 1](torch.cat([y, features[k]], dim=1))
        pixels = self.pixel(y)  # (N, P, R, C)
        n, _, h, w = deep.shape
        positions = _sine_positions(h, w, self.queries.embedding_dim, x.device)
        memory = self.tokens(deep.flatten(2).transpose(1, 2)) + positions
        slots = self.decoder(self.queries.weight[None].expand(n, -1, -1), memory)  # (N, K, D)
        return slot_logits(self.slot_pixel(slots), self.slot_absent(slots), pixels, self.absent_bias)
