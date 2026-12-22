"""RowNet training loop over crops held in memory: horizontal flips, brightness jitter, AdamW, one-cycle, AMP."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from wct.domain.types import BoolArray, ByteArray, Float32Array
from wct.models.row_loss import batch_loss
from wct.models.rownet import as_input


@dataclass(frozen=True)
class RowTrainConfig:
    """Optimisation settings.

    Attributes:
        epochs: Passes over the crops.
        batch: Crops per step.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.
        seed: Seed of the batch order and augmentation.
    """

    epochs: int = 12
    batch: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0


def train_rows(
    model: nn.Module,
    images: ByteArray,
    targets: Float32Array,
    zones: BoolArray,
    cfg: RowTrainConfig,
    device: str,
    log: Callable[[str], None] = print,
    on_epoch: Callable[[int, dict[str, Any]], None] | None = None,
    max_steps: int = 0,
    resume: dict[str, Any] | None = None,
) -> list[float]:
    """Trains ``model`` in place.

    Args:
        model: RowNet (wrapped for several GPUs by the caller if wanted), on ``device``.
        images: ``(n, rows, width, 3)`` uint8 crops.
        targets: ``(n, slots, rows / 2)`` float32 curve columns in bins, NaN-padded.
        zones: ``(n, rows / 2, width / 2)`` bool zone cells.
        cfg: Optimisation settings.
        device: Torch device string.
        log: Receives one line per epoch.
        on_epoch: Called after every epoch with the 1-based epoch number and the training state (``resume``
            accepts it; the caller saves it next to the model's weights).
        max_steps: Stop after this many steps in total (0: no limit; for smoke runs).
        resume: A state from ``on_epoch``, with ``model`` already holding that epoch's weights: training continues
            with the next epoch (optimiser, schedule, loss scaler and random streams restored).

    Returns:
        Mean sampled loss of every epoch, the resumed epochs included.
    """
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    steps = max(1, len(images) // cfg.batch)
    total = cfg.epochs * steps if not max_steps else min(max_steps, cfg.epochs * steps)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total, pct_start=min(0.5, max(0.1, 3 / total))
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)
    n_cols = zones.shape[2]
    history: list[float] = []
    first = 0
    if resume is not None:
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        scaler.load_state_dict(resume["scaler"])
        rng.bit_generator.state = resume["rng"]
        torch.set_rng_state(resume["torch_rng"])
        if use_amp and resume["cuda_rng"]:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        history = list(resume["history"])
        first = int(resume["epoch"])
    start, done = time.time(), first * steps
    for epoch in range(first, cfg.epochs):
        model.train()
        order = rng.permutation(len(images))
        losses = []
        for step in range(steps):
            idx = np.sort(order[step * cfg.batch : (step + 1) * cfg.batch])
            x = as_input(images[idx], device)
            t = targets[idx].copy()
            z = zones[idx].copy()
            if rng.random() < 0.5:
                x = x.flip(3).contiguous()
                t = (n_cols - 1) - t
                z = z[:, :, ::-1].copy()
            x = (x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=device))).clamp_(0, 1)
            crop_targets = [ti[np.isfinite(ti).any(axis=1)] for ti in t]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = batch_loss(logits, crop_targets, list(z))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            done += 1
            if step % 20 == 0:
                losses.append(float(loss.item()))
            if max_steps and done >= total:
                break
        history.append(float(np.mean(losses)))
        log(f"epoch {epoch + 1}/{cfg.epochs} loss {history[-1]:.4f} {time.time() - start:.0f} s")
        if on_epoch is not None:
            on_epoch(
                epoch + 1,
                {
                    "epoch": epoch + 1,
                    "history": list(history),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if use_amp else [],
                },
            )
        if max_steps and done >= total:
            break
    model.eval()
    return history
