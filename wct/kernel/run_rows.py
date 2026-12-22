"""The RowNet kernel run: crops from b01-b11 -> RowNet -> slot tracks of b12 and test wells (IDEAS N4).

Outputs under ``/kaggle/working``: ``rownet.pt``, ``tracks_b12/<id>.npz``, ``tracks_test/<id>.npz``, ``run.json``
(settings, timings, loss history). A tracks file holds, for every kept slot of every crop of the scan's
``RowTiling``: ``x`` (column in bins x 64, uint16), ``p`` (presence x 255, uint8), ``crop`` (crop index) and
``size`` (scan width, height). Curves are decoded locally (``wct.tracing.row_stitch``), where decoding can be tuned
on b12 without GPU time. Worker processes are started before CUDA is touched.

With ``weights_from`` set, no crops are cut and nothing is trained: the earlier kernel's ``rownet.pt`` (attached as a
kernel source) is loaded and only the tracks are written, optionally with flip test-time augmentation. With
``init_from`` set, training starts from the earlier kernel's ``rownet.pt`` instead of random weights.
``scan_paths``, ``load_rownet`` and ``write_tracks`` are also what ``python -m wct predict-rows`` runs on the Mac.

After every epoch the full training state is saved (``train_state.pt``); a run that finds one in its output folder
(a spot VM restarted after a stop, ``python -m wct gcp``) cuts the same seeded crops again and continues with the
next epoch. ``sets`` chooses which scan sets get tracks; empty for a training-only run.

With ``stream`` set, training runs on rounds of fresh crops instead (``wct.kernel.row_rounds``,
``wct.models.row_stream``): ``rownet.pt`` then holds the averaged weights and is saved at every evaluation, and
``rownet_raw.pt`` the last ones; such a run does not resume.
"""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from wct.domain.errors import ConfigurationError
from wct.domain.types import BoolArray, ByteArray, Float32Array
from wct.kernel.common import free_gb, log, resident_gb, seed_everything
from wct.kernel.config import RowKernelConfig
from wct.kernel.data import StoredScans, find, read_rgb, row_crops_of_well, train_rows, train_zones
from wct.kernel.flat_scans import FlatStyle
from wct.kernel.row_rounds import CropRounds, Crops, Well
from wct.models.row_blend import blend_nets
from wct.models.row_infer import predict_tracks
from wct.models.row_stream import RowStreamConfig, train_stream
from wct.models.row_train import train_rows as fit
from wct.models.rownet import RowModelConfig

X_SCALE = 64  # stored column = bins x 64 (uint16 holds 1,024 bins at 1/64 bin)


def _prepare_crops(cfg: RowKernelConfig, pool: Any, root: str) -> tuple[ByteArray, Float32Array, BoolArray]:
    ids = sorted(train_zones(cfg.train_batches, root))
    if cfg.train_wells:
        ids = sorted(np.random.default_rng(cfg.seed).permutation(ids)[: cfg.train_wells].tolist())
    table = train_rows(cfg.train_batches, root, keep=set(ids))
    tasks = [(w, *table[w], cfg.crops, cfg.seed, root) for w in ids]
    del table
    n = len(tasks) * cfg.crops.per_well
    rows, width, out_rows = cfg.crops.rows, cfg.crops.width, cfg.crops.rows // 2
    images = np.empty((n, rows, width, 3), np.uint8)
    targets = np.empty((n, cfg.crops.max_curves, out_rows), np.float32)
    zones = np.empty((n, out_rows, width // 2), bool)
    filled = 0
    for k, (im, tg, zn) in enumerate(pool.imap(row_crops_of_well, tasks, chunksize=2)):
        images[filled : filled + len(im)] = im
        targets[filled : filled + len(im)] = tg
        zones[filled : filled + len(im)] = zn
        filled += len(im)
        if (k + 1) % 100 == 0:
            log(f"crops from {k + 1} / {len(tasks)} wells; resident memory {resident_gb():.1f} GB")
    per_crop = np.isfinite(targets[:filled]).any(axis=2).sum(axis=1)
    log(
        f"{filled} crops from {len(tasks)} wells; "
        f"curves per crop median {np.median(per_crop):.0f}, max {per_crop.max()}"
    )
    return images[:filled], targets[:filled], zones[:filled]


def _stream_rounds(cfg: RowKernelConfig, stream: RowStreamConfig, root: str) -> tuple[CropRounds, Crops]:
    """The training rounds (their workers started) and the held-out crops: 3 of every third b12 well, seed 7."""
    folders = {b: find(f"train_images_{b}", root) for b in (*cfg.train_batches, "b12")}
    table = train_rows((*cfg.train_batches, "b12"), root)
    wells = {w: Well.pack(folders[b] / f"{w}.tif", curves, zone) for w, (b, curves, zone) in table.items()}
    held = sorted(w for w, row in table.items() if row[0] == "b12")[::3]
    ids = sorted(w for w, row in table.items() if row[0] != "b12")
    del table
    if cfg.train_wells:
        ids = sorted(np.random.default_rng(cfg.seed).permutation(ids)[: cfg.train_wells].tolist())
    repeats: dict[str, int] = {}
    if stream.flat_visits > 1 or stream.bilevel_share or stream.palette_share:
        stored = StoredScans.read({w: wells[w].image for w in ids})
        repeats = dict.fromkeys(stored.flat, stream.flat_visits)
        if stream.bilevel_share or stream.palette_share:
            style = FlatStyle(stream.bilevel_share, stream.palette_share, stored.palettes)
            wells.update({w: wells[w]._replace(style=style) for w in stored.colour})
            log(
                f"{len(stored.colour)} colour scans: {stream.bilevel_share:.0%} of their crops redrawn in black and "
                f"white, {stream.palette_share:.0%} with the colours of one of {len(stored.palettes)} palette scans"
            )
    rounds = CropRounds(wells, ids, cfg.crops, stream.rounds, stream.wells_per_round, cfg.seed, cfg.workers, repeats)
    log(
        f"{len(ids)} training wells, {len(repeats)} of them visited {stream.flat_visits} times a pass, {rounds.crops} "
        f"crops planned; resident memory {resident_gb():.1f} GB, free {free_gb():.1f} GB"
    )
    return rounds, rounds.cut([(w, 0) for w in held], replace(cfg.crops, per_well=3))


def _train_stream(
    cfg: RowKernelConfig, stream: RowStreamConfig, root: str, out: Path
) -> tuple[nn.Module, dict[str, Any]]:
    """Trains on rounds of fresh crops; returns the averaged network and the report."""
    rounds, held_out = _stream_rounds(cfg, stream, root)
    with rounds:
        torch.backends.cudnn.benchmark = True
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        report: dict[str, Any] = {}
        if cfg.init_from:
            init = find(cfg.init_from, root) / "rownet.pt"
            net = load_rownet(init, cfg.model)
            report["init_weights"] = str(init)
        else:
            net = cfg.model.build(pretrained=bool(cfg.model.encoder))
        net = net.to(device)
        log(f"device {device}, GPUs {torch.cuda.device_count()}, parameters {sum(p.numel() for p in net.parameters())}")

        def save(ema: nn.Module) -> None:
            torch.save(ema.state_dict(), out / "rownet.pt")
            torch.save(net.state_dict(), out / "rownet_raw.pt")

        steps = stream.rounds * (stream.wells_per_round * cfg.crops.per_well // stream.batch)
        ema, trained = train_stream(net, rounds, stream, steps, cfg.seed, device, held_out, log, save, free_gb)
    return ema, {**report, **trained}


def save_tracks(path: Path, size: tuple[int, int], tracks: list[tuple[Float32Array, Float32Array]]) -> None:
    """Writes one scan's slot tracks as ``<id>.npz`` (columns at 1/64 bin in uint16, presence in 1/255 in uint8).

    Args:
        path: Output file.
        size: The scan's native ``(width, height)``.
        tracks: Per crop, ``(k, R)`` columns in bins and presence of its kept slots.
    """
    xs = [np.clip(np.rint(x * X_SCALE), 0, 65535).astype(np.uint16) for x, _ in tracks]
    ps = [np.rint(p * 255).astype(np.uint8) for _, p in tracks]
    crop = np.concatenate([np.full(len(x), i, np.int32) for i, (x, _) in enumerate(tracks)])
    r = tracks[0][0].shape[1] if tracks else 0
    np.savez_compressed(
        path,
        x=np.concatenate(xs) if xs else np.zeros((0, r), np.uint16),
        p=np.concatenate(ps) if ps else np.zeros((0, r), np.uint8),
        crop=crop,
        n_crops=np.array(len(tracks)),
        size=np.array(size),
    )


def load_rownet(path: Path, model: RowModelConfig) -> nn.Module:
    """RowNet of size ``model`` with the weights in ``path`` (a kernel's ``rownet.pt``), on the CPU.

    Args:
        path: The saved ``state_dict``.
        model: The network's size; must be the one the weights were trained with.

    Returns:
        The network, not yet in eval mode.
    """
    net = model.build()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net


def load_blend(paths: Sequence[Path], model: RowModelConfig, how: str = "distributions") -> nn.Module:
    """One network from one or more saved RowNets of size ``model``, on the CPU (``blend_nets``).

    Args:
        paths: The saved ``state_dict`` files.
        model: The size of every network.
        how: ``weights`` or ``distributions``.
    """
    return blend_nets([load_rownet(path, model) for path in paths], how)


def scan_paths(well_set: str, root: str, limit: int = 0) -> list[Path]:
    """The scans the kernel writes tracks for, in its order: ``b12`` or ``test`` (both test folders).

    Args:
        well_set: ``b12`` or ``test``.
        root: Where the data folders are (the input mount, or ``data/raw`` locally).
        limit: Only the first ``limit`` scans; 0 for all.

    Returns:
        Sorted scan paths.

    Raises:
        ConfigurationError: For any other set name.
        DataNotFoundError: If a data folder is missing.
    """
    folders = {"b12": ("train_images_b12",), "test": ("test_images_01", "test_images_02")}
    if well_set not in folders:
        raise ConfigurationError(f"unknown RowNet scan set {well_set!r}; known: {', '.join(folders)}")
    paths = sorted(p for d in folders[well_set] for p in find(d, root).glob("*.tif"))
    return paths[:limit] if limit else paths


STATE_FILE = "train_state.pt"


def _save_state(path: Path, state: dict[str, Any]) -> None:
    """Writes the training state atomically (a spot VM can stop mid-write)."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _load_state(path: Path, net: nn.Module) -> dict[str, Any] | None:
    """The saved training state, with its weights loaded into ``net``; None when there is none."""
    if not path.exists():
        return None
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state["model"])
    return state


def _replicas(net: nn.Module) -> list[tuple[nn.Module, str]]:
    if not torch.cuda.is_available():
        return [(net.eval(), "cpu")]
    return [(copy.deepcopy(net).to(f"cuda:{k}").eval(), f"cuda:{k}") for k in range(torch.cuda.device_count())]


def write_tracks(replicas: list[tuple[nn.Module, str]], paths: list[Path], out_dir: Path, flip: bool = False) -> float:
    """Writes ``<out_dir>/<id>.npz`` for every scan, one thread per replica; returns the seconds taken.

    Args:
        replicas: ``(network in eval mode, its device)`` pairs, e.g. one per GPU, or ``[(net, "mps")]`` locally.
        paths: The scans.
        out_dir: Folder for the tracks files (created).
        flip: Flip test-time augmentation (``predict_tracks``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    def work(k: int) -> None:
        model, device = replicas[k]
        for j in range(k, len(paths), len(replicas)):
            image = read_rgb(paths[j])
            _, tracks = predict_tracks(model, image, device, flip=flip)
            save_tracks(out_dir / f"{paths[j].stem}.npz", (image.shape[1], image.shape[0]), tracks)
            if (j + 1) % 50 == 0:
                log(f"{out_dir.name}: about {j + 1} / {len(paths)}")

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
    """Runs the whole RowNet kernel.

    Args:
        config: ``RowKernelConfig.to_dict()``.
        sources_sha256: Hash of the embedded sources, recorded in ``run.json``.
        git_sha: Commit the kernel was built from.
        input_root: Where the datasets are mounted.
        out_dir: Where outputs are written.
    """
    out = Path(out_dir)
    cfg = RowKernelConfig.from_dict(config)
    seed_everything(cfg.seed)
    report: dict[str, Any] = {"config": config, "sources_sha256": sources_sha256, "git_sha": git_sha}
    log(f"RowNet: git {git_sha}, sources {sources_sha256[:12]}, torch {torch.__version__}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if cfg.weights_from:
        weights = find(cfg.weights_from, input_root) / "rownet.pt"
        net = load_rownet(weights, cfg.model)
        report["weights"] = str(weights)
        log(f"weights from {weights}; no training")
    elif cfg.stream is not None:
        net, trained = _train_stream(cfg, cfg.stream, input_root, out)
        report.update(trained)
    else:
        # Workers are forked before torch runs anything (threads held at fork can deadlock the children).
        with mp.get_context("fork").Pool(cfg.workers) as pool:
            t0 = time.time()
            images, targets, zones = _prepare_crops(cfg, pool, input_root)
            report["crops_seconds"] = time.time() - t0
        torch.backends.cudnn.benchmark = True
        net = cfg.model.build()
        resume = _load_state(out / STATE_FILE, net)
        if resume is not None:
            report["resumed_after_epoch"] = int(resume["epoch"])
            log(f"resuming after epoch {resume['epoch']} from {out / STATE_FILE}")
        elif cfg.init_from:
            init = find(cfg.init_from, input_root) / "rownet.pt"
            net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
            report["init_weights"] = str(init)
            log(f"training starts from {init}")
        net = net.to(device)
        model: nn.Module = nn.DataParallel(net) if torch.cuda.device_count() > 1 else net
        log(f"device {device}, GPUs {torch.cuda.device_count()}, parameters {sum(p.numel() for p in net.parameters())}")
        t0 = time.time()

        def checkpoint(epoch: int, state: dict[str, Any]) -> None:
            torch.save(net.state_dict(), out / "rownet.pt")
            _save_state(out / STATE_FILE, {**state, "model": net.state_dict()})
            log(f"checkpoint after epoch {epoch}; resident memory {resident_gb():.1f} GB")

        report["loss"] = fit(model, images, targets, zones, cfg.train, device, log, on_epoch=checkpoint, resume=resume)
        report["train_seconds"] = time.time() - t0
        del images, targets, zones
        torch.save(net.state_dict(), out / "rownet.pt")
    if torch.cuda.is_available():
        report["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        log(f"GPU memory peak {report['gpu_peak_gb']:.1f} GB")
    net.eval()
    replicas = _replicas(net)
    limits = {"b12": cfg.val_wells, "test": cfg.test_wells}
    for name in cfg.sets:
        paths = scan_paths(name, input_root, limits[name])
        key = "val_seconds" if name == "b12" else "test_seconds"
        report[key] = write_tracks(replicas, paths, out / f"tracks_{name}", cfg.tta_flip)
    (out / "run.json").write_text(json.dumps(report, indent=2))
    log("done")
