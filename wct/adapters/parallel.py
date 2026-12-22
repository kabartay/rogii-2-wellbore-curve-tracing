"""Task maps: in-process, or a pool of worker processes."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar

from wct.application.ports import TaskMap

T = TypeVar("T")
R = TypeVar("R")


class SerialTaskMap(TaskMap):
    """Runs every task in this process, in order."""

    def imap(self, fn: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Applies ``fn`` to each item in turn."""
        for item in items:
            yield fn(item)


class ProcessTaskMap(TaskMap):
    """Runs tasks in a pool of spawned worker processes (one task at a time per worker)."""

    def __init__(self, workers: int) -> None:
        self.workers = workers

    def imap(self, fn: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Applies ``fn`` to every item in the pool; results arrive as they finish."""
        with mp.get_context("spawn").Pool(self.workers, maxtasksperchild=20) as pool:
            yield from pool.imap_unordered(fn, list(items), chunksize=1)
