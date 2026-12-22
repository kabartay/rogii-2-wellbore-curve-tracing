"""The kernel run: crops from b01-b11 -> U-Net -> probability maps of b12 and test wells as PNG files.

Outputs under ``/kaggle/working``: ``unet.pt``, ``prob_b12/<id>.png``, ``prob_test/<id>.png``, ``run.json``
(settings, timings, loss history). Worker processes are started before CUDA is touched (a CUDA context does not
survive ``fork``).
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from wct.kernel.common import log as _log
from wct.kernel.common import resident_gb as _resident_gb
from wct.kernel.common import seed_everything as _seed_everything
from wct.kernel.config import KernelConfig
from wct.kernel.data import crops_of_well, find, read_rgb, train_zones
from wct.models.infer import predict_probability
from wct.models.train import train
from wct.models.unet import UNet


def _prepare_crops(cfg: KernelConfig, pool: Any, root: str) -> tuple[np.ndarray, np.ndarray]:
    zones = train_zones(cfg.train_batches, root)
    ids = sorted(zones)
    if cfg.train_wells:
        ids = sorted(np.random.default_rng(cfg.seed).permutation(ids)[: cfg.train_wells].tolist())
    tasks = [(w, zones[w][0], zones[w][1], cfg.crops, cfg.seed, root) for w in ids]
    n = len(tasks) * cfg.crops.per_well
    s = cfg.crops.size
    images = np.empty((n, s, s, 3), np.uint8)
    labels = np.empty((n, s, s), np.uint8)
    filled = 0
    for k, (im, lb) in enumerate(pool.imap(crops_of_well, tasks, chunksize=2)):
        images[filled : filled + len(im)] = im
        labels[filled : filled + len(lb)] = lb
        filled += len(im)
        if (k + 1) % 100 == 0:
            _log(f"crops from {k + 1} / {len(tasks)} wells")
    _log(f"{filled} crops from {len(tasks)} wells; curve share {float((labels[:filled] == 1).mean()):.4f}")
    return images[:filled], labels[:filled]


# Probabilities below this (of 255) are written as 0: the maps compress several times better, and every tracer
# thresholds far above it (0.15 * 255 = 38).
PROB_FLOOR = 16


def _replicas(net: nn.Module) -> list[tuple[nn.Module, str]]:
    """One eval-mode copy of the network per GPU (or the CPU)."""
    if not torch.cuda.is_available():
        return [(net.eval(), "cpu")]
    out = []
    for k in range(torch.cuda.device_count()):
        replica = copy.deepcopy(net).to(f"cuda:{k}").eval()
        out.append((replica, f"cuda:{k}"))
    return out


def _predict_folder(replicas: list[tuple[nn.Module, str]], paths: list[Path], out_dir: Path) -> float:
    """Writes ``<out_dir>/<id>.png`` for every scan; one thread per GPU (decoding and PNG writing overlap)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def work(k: int) -> None:
        model, device = replicas[k]
        for j in range(k, len(paths), len(replicas)):
            prob = predict_probability(model, read_rgb(paths[j]), device)
            prob[prob < PROB_FLOOR] = 0
            Image.fromarray(prob).save(out_dir / f"{paths[j].stem}.png", compress_level=1)
            if (j + 1) % 50 == 0:
                _log(f"{out_dir.name}: about {j + 1} / {len(paths)}")

    with ThreadPoolExecutor(len(replicas)) as pool:
        for future in [pool.submit(work, k) for k in range(len(replicas))]:
            future.result()
    return time.time() - start


def main(
    config: dict[str, Any],
    sources_sha256: str,
    git_sha: str,
    input_root: str = "/kaggle/input",
    out_dir: str = "/kaggle/working",
) -> None:
    """Runs the whole kernel.

    Args:
        config: ``KernelConfig.to_dict()``.
        sources_sha256: Hash of the embedded sources, recorded in ``run.json``.
        git_sha: Commit the kernel was built from.
        input_root: Where the datasets are mounted.
        out_dir: Where outputs are written.
    """
    out = Path(out_dir)
    cfg = KernelConfig.from_dict(config)
    _seed_everything(cfg.seed)
    report: dict[str, Any] = {"config": config, "sources_sha256": sources_sha256, "git_sha": git_sha}
    _log(f"git {git_sha}, sources {sources_sha256[:12]}, torch {torch.__version__}")
    with mp.get_context("fork").Pool(cfg.workers) as pool:  # before CUDA
        t0 = time.time()
        images, labels = _prepare_crops(cfg, pool, input_root)
        report["crops_seconds"] = time.time() - t0
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    net = UNet(cfg.channels).to(device)
    model: nn.Module = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
    _log(f"device {device}, GPUs {torch.cuda.device_count()}, parameters {sum(p.numel() for p in net.parameters())}")
    t0 = time.time()

    def checkpoint(epoch: int) -> None:
        torch.save(net.state_dict(), out / "unet.pt")
        _log(f"checkpoint after epoch {epoch}; resident memory {_resident_gb():.1f} GB")

    report["loss"] = train(model, images, labels, cfg.train, device, _log, on_epoch=checkpoint)
    report["train_seconds"] = time.time() - t0
    del images, labels
    net.eval()
    torch.save(net.state_dict(), out / "unet.pt")
    val = sorted(find("train_images_b12", input_root).glob("*.tif"))
    if cfg.val_wells:
        val = val[: cfg.val_wells]
    replicas = _replicas(net)
    report["val_seconds"] = _predict_folder(replicas, val, out / "prob_b12")
    test = sorted(p for d in ("test_images_01", "test_images_02") for p in find(d, input_root).glob("*.tif"))
    if cfg.test_wells:
        test = test[: cfg.test_wells]
    report["test_seconds"] = _predict_folder(replicas, test, out / "prob_test")
    (out / "run.json").write_text(json.dumps(report, indent=2))
    _log("done")
