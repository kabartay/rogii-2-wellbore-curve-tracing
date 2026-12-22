"""Rounds of RowNet training crops, cut by worker processes while the network trains on the round before.

Every pass over the wells is a new random order and every visit to a well draws new crops, seeded by the run, the
pass and the well, so the crops do not depend on the number of workers. At most one round waits in memory.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import sys
import zlib
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any, NamedTuple

import numpy as np
import torch

from wct.domain.curves import parse_curves
from wct.domain.types import BoolArray, ByteArray, Float32Array
from wct.domain.zone import Zone
from wct.kernel.data import read_rgb
from wct.kernel.flat_scans import FlatStyle
from wct.models.row_targets import RowCropConfig, sample_row_crops

Crops = tuple[ByteArray, Float32Array, BoolArray]


class Well(NamedTuple):
    """One training well: its scan, annotated curves (zlib-compressed JSON), zone (JSON) and style of its crops."""

    image: Path
    curves: bytes
    zone: str
    style: FlatStyle | None = None

    @classmethod
    def pack(cls, image: Path, curves: str, zone: str) -> Well:
        """The well with its curve JSON compressed (the texts of b01-b11 take about 4 GB)."""
        return cls(image, zlib.compress(curves.encode(), 1), zone)


_WELLS: dict[str, Well] = {}  # set before the workers fork, so the curves are shared, not copied


def _one_thread() -> None:
    torch.set_num_threads(1)


def _release_memory() -> None:
    """Hands freed memory back to the system (glibc keeps it, and one long scan takes over a gigabyte)."""
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _cut(task: tuple[str, list[int], RowCropConfig]) -> Crops:
    well_id, seed, cfg = task
    well = _WELLS[well_id]
    rng = np.random.default_rng([*seed, zlib.crc32(well_id.encode())])
    curves = parse_curves(zlib.decompress(well.curves).decode(), well_id)
    rects = Zone.parse(well.zone, well_id).rects
    crops = sample_row_crops(read_rgb(well.image), curves, rects, rng, cfg, well.style)
    del curves
    _release_memory()
    return crops


def visit_order(
    wells: list[str], visits: int, seed: int, repeats: Mapping[str, int] | None = None
) -> list[tuple[str, int]]:
    """``visits`` (well, visit number) pairs: whole passes over the wells, each in its own random order.

    Args:
        wells: The wells.
        visits: Number of pairs.
        seed: Seed of the orders.
        repeats: Times a well occurs in every pass (1 if missing). Its visit numbers differ, so its crops do too.
    """
    times = [(repeats or {}).get(w, 1) for w in wells]
    entries = [(w, k, n) for w, n in zip(wells, times, strict=True) for k in range(n)]
    out: list[tuple[str, int]] = []
    number = 0
    while len(out) < visits and entries:
        order = np.random.default_rng([seed, number]).permutation(len(entries))
        out += [(w, number * n + k) for w, k, n in (entries[int(i)] for i in order)]
        number += 1
    return out[:visits]


class CropRounds:
    """Iterates over rounds of crops. Create it before torch touches a GPU (its workers are forked).

    Args:
        wells: Every well that may be cut, by id.
        ids: The training wells among them.
        cfg: Crop sampling.
        rounds: Number of rounds.
        wells_per_round: Wells per round, each giving ``cfg.per_well`` crops.
        seed: Seed of the orders and crops.
        workers: Worker processes.
        repeats: Times a well is visited in every pass (1 if missing).
    """

    def __init__(
        self,
        wells: dict[str, Well],
        ids: list[str],
        cfg: RowCropConfig,
        rounds: int,
        wells_per_round: int,
        seed: int,
        workers: int,
        repeats: Mapping[str, int] | None = None,
    ) -> None:
        self.cfg = cfg
        self.seed = seed
        self.wells_per_round = wells_per_round
        self.visits = visit_order(sorted(ids), rounds * wells_per_round, seed, repeats)
        _WELLS.clear()
        _WELLS.update(wells)
        self._pool = mp.get_context("fork").Pool(workers, initializer=_one_thread)

    @property
    def crops(self) -> int:
        """Crops over all rounds."""
        return len(self.visits) * self.cfg.per_well

    def __enter__(self) -> CropRounds:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._pool.terminate()
        self._pool.join()

    def cut(self, visits: list[tuple[str, int]], cfg: RowCropConfig | None = None) -> Crops:
        """The crops of ``visits``, in order, with ``cfg`` instead of the rounds' sampling if given."""
        cfg = cfg or self.cfg
        tasks = [(well, [self.seed, number], cfg) for well, number in visits]
        n, out_rows = len(tasks) * cfg.per_well, cfg.rows // 2
        images = np.empty((n, cfg.rows, cfg.width, 3), np.uint8)
        targets = np.empty((n, cfg.max_curves, out_rows), np.float32)
        zones = np.empty((n, out_rows, cfg.width // 2), bool)
        parts: Any = self._pool.imap(_cut, tasks)
        for k, (im, tg, zn) in enumerate(parts):
            at = slice(k * cfg.per_well, (k + 1) * cfg.per_well)
            images[at], targets[at], zones[at] = im, tg, zn
        return images, targets, zones

    def __iter__(self) -> Iterator[Crops]:
        """Every round's crops; the next round is cut while the caller works on the current one."""
        size = self.wells_per_round
        chunks = [self.visits[a : a + size] for a in range(0, len(self.visits), size)]
        with ThreadPoolExecutor(1) as ahead:
            waiting = [ahead.submit(self.cut, chunk) for chunk in chunks[:1]]
            for k in range(len(chunks)):
                crops = waiting.pop().result()
                waiting += [ahead.submit(self.cut, chunk) for chunk in chunks[k + 1 : k + 2]]
                yield crops
