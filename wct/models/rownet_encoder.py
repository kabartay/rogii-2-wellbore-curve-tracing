"""RowNet with a published ImageNet encoder as its trunk (OpenSpec ``row-pretrained``).

A timm encoder gives features at strides 2 to 32; a U-Net decoder brings them back to stride 2. The slots attend to
the decoder's stride-16 map and score every stride-2 pixel as in ``wct.models.rownet``. Every transformer layer's
slots can be scored, so training can supervise any of them (``layer_logits``). Same input and output as ``RowNet``.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from wct.domain.errors import ConfigurationError
from wct.models.rownet import _block, _mlp, _sine_positions, slot_logits

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
STRIDES = [2, 4, 8, 16, 32]


class EncoderRowNet(nn.Module):
    """Curve slots over a scaled scan crop, on a pretrained trunk.

    Args:
        encoder: timm model name with features at strides 2, 4, 8, 16 and 32.
        widths: Decoder channels at strides 2, 4, 8 and 16.
        slots: Number of curve slots.
        dim: Width of the slot embeddings and the transformer.
        pixel_dim: Width of the pixel embeddings the slots score.
        layers: Transformer decoder layers.
        pretrained: Download the encoder's published weights.

    Raises:
        ConfigurationError: If the encoder's strides or the number of widths do not fit.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        encoder: str,
        widths: tuple[int, ...] = (48, 64, 128, 192),
        slots: int = 32,
        dim: int = 192,
        pixel_dim: int = 96,
        layers: int = 6,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        import timm

        trunk: Any = timm.create_model(encoder, pretrained=pretrained, features_only=True)
        strides, channels = trunk.feature_info.reduction(), trunk.feature_info.channels()
        if strides != STRIDES or len(widths) != len(STRIDES) - 1:
            raise ConfigurationError(f"encoder {encoder} (strides {strides}) does not fit decoder widths {widths}")
        self.encoder = trunk
        above = [*widths[1:], channels[-1]]
        self.decoders = nn.ModuleList([_block(above[k] + channels[k], widths[k]) for k in range(len(widths))])
        self.pixel = nn.Conv2d(widths[0], pixel_dim, 1)
        self.tokens = nn.Linear(widths[-1], dim)
        self.queries = nn.Embedding(slots, dim)
        layer = nn.TransformerDecoderLayer(dim, 8, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(dim)
        self.slot_pixel = _mlp(dim, pixel_dim)
        self.slot_absent = _mlp(dim, 2 * pixel_dim)
        self.absent_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    @property
    def depth(self) -> int:
        """Number of transformer layers."""
        return len(self.decoder.layers)

    def layer_logits(self, x: torch.Tensor, wanted: Collection[int]) -> list[torch.Tensor]:
        """``forward``'s logits after each ``wanted`` transformer layer, in order; layer ``depth - 1`` is the answer."""
        features = self.encoder((x - self.mean) / self.std)
        y = features[-1]
        coarse = y
        for k in range(len(self.decoders) - 1, -1, -1):
            y = F.interpolate(y, size=features[k].shape[-2:], mode="bilinear", align_corners=False)
            y = self.decoders[k](torch.cat([y, features[k]], dim=1))
            if k == len(self.decoders) - 1:
                coarse = y
        pixels = self.pixel(y)
        n, _, h, w = coarse.shape
        memory = self.tokens(coarse.flatten(2).transpose(1, 2))
        memory = memory + _sine_positions(h, w, memory.shape[-1], x.device)
        slots = self.queries.weight[None].expand(n, -1, -1)
        out = []
        for k, layer in enumerate(self.decoder.layers):
            slots = layer(slots, memory)
            if k in wanted:
                s = self.norm(slots)
                out.append(slot_logits(self.slot_pixel(s), self.slot_absent(s), pixels, self.absent_bias))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(N, slots, H / 2, W / 2 + 1)`` for RGB input ``(N, 3, H, W)`` scaled to 0..1."""
        return self.layer_logits(x, {self.depth - 1})[-1]
