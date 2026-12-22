"""Training loop over crops held in memory: flips and brightness augmentation, AdamW, one-cycle schedule, AMP."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from wct.domain.types import ByteArray
from wct.models.loss import curve_loss


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings.

    Attributes:
        epochs: Passes over the crops.
        batch: Crops per step.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        pos_weight: Cross-entropy weight of curve pixels.
        seed: Seed of the batch order and augmentation.
    """

    epochs: int = 14
    batch: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    pos_weight: float = 4.0
    seed: int = 0


def train(
    model: nn.Module,
    images: ByteArray,
    labels: ByteArray,
    cfg: TrainConfig,
    device: str,
    log: Callable[[str], None] = print,
    on_epoch: Callable[[int], None] | None = None,
) -> list[float]:
    """Trains ``model`` in place.

    Args:
        model: The network (wrapped for several GPUs by the caller if wanted), on ``device``.
        images: ``(n, S, S, 3)`` uint8 crops.
        labels: ``(n, S, S)`` uint8 labels.
        cfg: Optimisation settings.
        device: Torch device string.
        log: Receives one line per epoch.
        on_epoch: Called with the 1-based epoch number after every epoch (checkpoints, memory reports).

    Returns:
        Mean sampled loss of every epoch.
    """
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    steps = max(1, len(images) // cfg.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.15)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)
    history = []
    start = time.time()
    # Batches are copied into the same buffers every step: no per-step allocation of 12 MB arrays, whose churn can
    # grow the resident size over a long run (wct-w4000 v1 was killed after epoch 14).
    x_buf = np.empty((cfg.batch, *images.shape[1:]), dtype=images.dtype)
    y_buf = np.empty((cfg.batch, *labels.shape[1:]), dtype=labels.dtype)
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(images))
        losses = []
        for step in range(steps):
            idx = np.sort(order[step * cfg.batch : (step + 1) * cfg.batch])
            n = len(idx)
            np.take(images, idx, axis=0, out=x_buf[:n])
            np.take(labels, idx, axis=0, out=y_buf[:n])
            x = torch.from_numpy(x_buf[:n]).to(device).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(y_buf[:n]).to(device)
            if rng.random() < 0.5:
                x, y = x.flip(3), y.flip(2)
            if rng.random() < 0.5:
                x, y = x.flip(2), y.flip(1)
            x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=device))).clamp_(0, 1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = curve_loss(logits, y, cfg.pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 50 == 0:
                losses.append(float(loss.item()))
        history.append(float(np.mean(losses)))
        log(f"epoch {epoch + 1}/{cfg.epochs} loss {history[-1]:.4f} {time.time() - start:.0f} s")
        if on_epoch is not None:
            on_epoch(epoch + 1)
    model.eval()
    return history
