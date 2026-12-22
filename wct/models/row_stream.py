"""RowNet training on rounds of freshly cut crops (OpenSpec ``row-pretrained``).

``wct.models.row_train`` repeats one set of crops held in memory. Here the caller hands over a new set every round,
so no crop needs to be seen twice. The learning rate follows the share of the planned steps done or of the time limit
used, whichever is larger, so a slow machine still ends at the final rate. The weights kept for inference are an
exponential moving average of the trained ones. The loss runs inside the replicated module, so with several GPUs each
computes its own.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from wct.domain.types import BoolArray, ByteArray, Float32Array
from wct.models.row_loss import batched_losses
from wct.models.rownet_encoder import EncoderRowNet

Crops = tuple[ByteArray, Float32Array, BoolArray]


@dataclass(frozen=True)
class RowStreamConfig:
    """Optimisation settings.

    Attributes:
        rounds: Sets of crops trained on, each once.
        wells_per_round: Wells each round's crops are cut from.
        max_hours: Time limit of training.
        batch: Crops per step, over all GPUs.
        lr: Peak learning rate of everything but the encoder.
        encoder_lr: Peak learning rate of the pretrained encoder.
        weight_decay: AdamW weight decay of the weight matrices (none on norms and biases).
        warmup: Share of the run with a rising learning rate.
        final: Last learning rate as a share of the peak.
        clip: Largest gradient norm.
        ema: Decay of the averaged weights per step.
        aux: Weight of the loss of one earlier transformer layer, drawn at random every step.
        eval_every: Rounds between losses on the held-out crops.
        flat_visits: Visits of a palette or bilevel scan's well per pass (other wells get one). These scans are 38% of
            test and 13% of b12, and the networks before this one did worse on them (2026-12-17).
        bilevel_share: Share of the crops of colour scans redrawn in black and white (``wct.kernel.flat_scans``).
        palette_share: Share of them redrawn with the colours of a palette scan of the training wells.
        min_free_gb: Training ends early, with its weights saved, when the machine has less free memory than this.
    """

    rounds: int
    wells_per_round: int = 344
    max_hours: float = 10.5
    batch: int = 16
    lr: float = 8e-4
    encoder_lr: float = 4e-4
    weight_decay: float = 0.02
    warmup: float = 0.03
    final: float = 0.01
    clip: float = 2.0
    ema: float = 0.999
    aux: float = 1.0
    eval_every: int = 16
    flat_visits: int = 1
    bilevel_share: float = 0.0
    palette_share: float = 0.0
    min_free_gb: float = 1.5


def rate(progress: float, warmup: float, final: float) -> float:
    """Learning rate as a share of its peak at ``progress`` in 0..1: linear rise, then a cosine to ``final``."""
    if progress < warmup:
        return max(progress / warmup, 1e-3)
    t = min((progress - warmup) / (1 - warmup), 1.0)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * t))


def augment(
    x: torch.Tensor, targets: torch.Tensor, zones: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random mirroring, contrast, brightness and colour gain per crop; one crop in ten becomes grey.

    Args:
        x: ``(N, 3, H, W)`` crops in 0..1.
        targets: ``(N, G, R)`` columns in bins, NaN where absent.
        zones: ``(N, R, C)`` zone cells.
    """
    n, device = len(x), x.device
    mirror = torch.rand(n, device=device) < 0.5
    x = torch.where(mirror[:, None, None, None], x.flip(3), x)
    targets = torch.where(mirror[:, None, None], (zones.shape[2] - 1) - targets, targets)
    zones = torch.where(mirror[:, None, None], zones.flip(2), zones)
    grey = torch.rand(n, 1, 1, 1, device=device) < 0.1
    x = torch.where(grey, x.mean(dim=1, keepdim=True).expand_as(x), x)
    contrast = 0.7 + 0.6 * torch.rand(n, 1, 1, 1, device=device)
    gain = (0.85 + 0.3 * torch.rand(n, 1, 1, 1, device=device)) * (0.94 + 0.12 * torch.rand(n, 3, 1, 1, device=device))
    return (((x - 0.5) * contrast + 0.5) * gain).clamp(0, 1), targets, zones


class RowLoss(nn.Module):
    """A RowNet with its loss: crops in, one loss per crop out.

    Args:
        net: The network; in training, ``EncoderRowNet`` is also supervised after one earlier transformer layer drawn at
            random every step (all of them made a step 1.7 times slower, 2026-12-17).
        aux: Weight of that earlier layer's loss.
        device_type: ``cuda`` runs the network in half precision.
    """

    def __init__(self, net: nn.Module, aux: float, device_type: str) -> None:
        super().__init__()
        self.net = net
        self.aux = aux
        self.amp = device_type == "cuda"

    def forward(self, images: torch.Tensor, targets: torch.Tensor, zones: torch.Tensor) -> torch.Tensor:
        """``(N,)`` losses of ``(N, H, W, 3)`` uint8 crops; in training mode the crops are augmented."""
        net = self.net
        x = images.permute(0, 3, 1, 2).contiguous().float() / 255
        if self.training:
            x, targets, zones = augment(x, targets, zones)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            if self.training and self.aux and isinstance(net, EncoderRowNet) and net.depth > 1:
                early = int(torch.randint(net.depth - 1, (1,)))
                layers = net.layer_logits(x, {early, net.depth - 1})
            else:
                layers = [net(x)]
        loss = batched_losses(layers[-1], targets, zones)
        for early_logits in layers[:-1]:
            loss = loss + self.aux * batched_losses(early_logits, targets, zones)
        return loss


def _groups(net: nn.Module, cfg: RowStreamConfig) -> list[dict[str, object]]:
    """AdamW groups: encoder or not, weight matrices decayed or not."""
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, p in net.named_parameters():
        groups.setdefault((name.startswith("encoder."), p.ndim > 1 and "queries" not in name), []).append(p)
    return [
        {"params": ps, "peak": cfg.encoder_lr if enc else cfg.lr, "weight_decay": cfg.weight_decay if decay else 0.0}
        for (enc, decay), ps in groups.items()
    ]


@torch.no_grad()
def _average(ema: nn.Module, net: nn.Module, decay: float) -> None:
    for mean, value in zip(ema.parameters(), net.parameters(), strict=True):
        mean.lerp_(value, 1 - decay)
    for kept, buffer in zip(ema.buffers(), net.buffers(), strict=True):
        kept.copy_(buffer)


def _tensors(crops: Crops, idx: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images, targets, zones = (torch.from_numpy(a[idx]).to(device) for a in crops)
    return images, targets, zones


@torch.no_grad()
def held_out_loss(net: nn.Module, crops: Crops, device: str, batch: int = 8) -> float:
    """Mean loss of ``net`` on ``crops``, without augmentation."""
    model = RowLoss(net, 0.0, device.split(":")[0]).eval()
    n = len(crops[0])
    losses = [model(*_tensors(crops, np.arange(a, min(a + batch, n)), device)) for a in range(0, n, batch)]
    return float(torch.cat(losses).mean())


def train_stream(
    net: nn.Module,
    rounds: Iterable[Crops],
    cfg: RowStreamConfig,
    steps: int,
    seed: int,
    device: str,
    held_out: Crops | None = None,
    log: Callable[[str], None] = print,
    on_eval: Callable[[nn.Module], None] | None = None,
    free_gb: Callable[[], float] = lambda: math.inf,
) -> tuple[nn.Module, dict[str, object]]:
    """Trains ``net`` in place on every round once.

    Args:
        net: The network, on ``device``.
        rounds: Each round's ``(images, targets, zones)`` (``wct.models.row_targets.sample_row_crops``).
        cfg: Optimisation settings.
        steps: Planned steps in all.
        seed: Seed of the batch order and the augmentation.
        device: Torch device string; with several GPUs the batch is split over them.
        held_out: Crops whose loss is logged every ``cfg.eval_every`` rounds and at the end.
        log: Receives one line per round and evaluation.
        on_eval: Receives the averaged network at every evaluation (to save it).
        free_gb: The machine's free memory in GB.

    Returns:
        The averaged network in eval mode, and the report: steps done, loss per round, held-out losses, seconds.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ema = copy.deepcopy(net).eval()
    loss_net: nn.Module = RowLoss(net, cfg.aux, device.split(":")[0])
    if device.startswith("cuda") and torch.cuda.device_count() > 1:
        loss_net = nn.DataParallel(loss_net)
    opt = torch.optim.AdamW(_groups(net, cfg), lr=cfg.lr)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    history: list[float] = []
    evals: list[tuple[int, float]] = []
    start, done, limit = time.time(), 0, cfg.max_hours * 3600

    def evaluate() -> None:
        if held_out is not None:
            evals.append((done, held_out_loss(ema, held_out, device)))
            log(f"held-out loss {evals[-1][1]:.4f} after {done} steps")
        if on_eval is not None:
            on_eval(ema)

    for number, crops in enumerate(rounds, start=1):
        loss_net.train()
        order = rng.permutation(len(crops[0]))
        losses: list[float] = []
        waited, lowest = time.time(), math.inf
        for a in range(0, len(order) - cfg.batch + 1, cfg.batch):
            progress = max(done / max(steps, 1), (time.time() - start) / limit)
            for group in opt.param_groups:
                group["lr"] = group["peak"] * rate(progress, cfg.warmup, cfg.final)
            loss = loss_net(*_tensors(crops, np.sort(order[a : a + cfg.batch]), device)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            done += 1
            _average(ema, net, min(cfg.ema, (1 + done) / (10 + done)))
            if done % 10 == 0 or not losses:
                losses.append(float(loss.item()))
                lowest = min(lowest, free_gb())
                if lowest < cfg.min_free_gb:
                    break
        history.append(float(np.mean(losses)) if losses else float("nan"))
        now = time.time()
        log(
            f"round {number}/{cfg.rounds} loss {history[-1]:.4f} step {done}/{steps} "
            f"{now - start:.0f} s, {len(order) / max(now - waited, 1e-9):.1f} crops/s while training, "
            f"least free memory {lowest:.1f} GB"
        )
        if lowest < cfg.min_free_gb:
            log(f"stopped in round {number}: less than {cfg.min_free_gb} GB of memory left")
            break
        if number % cfg.eval_every == 0:
            evaluate()
        if time.time() - start > limit:
            log(f"time limit of {cfg.max_hours} h reached after round {number}")
            break
    if not evals or evals[-1][0] != done:
        evaluate()
    report = {"steps": done, "loss": history, "held_out": evals, "train_seconds": time.time() - start}
    return ema, report
