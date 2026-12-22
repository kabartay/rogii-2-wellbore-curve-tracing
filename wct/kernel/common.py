"""Helpers shared by the kernel entry points (``run``: U-Net maps; ``run_rows``: RowNet tracks)."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch


def log(message: str) -> None:
    """Prints a time-stamped line at once (kernel logs are read while the run goes on)."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resident_gb() -> float:
    """Resident memory of this process in GB (Linux ``/proc``; 0 elsewhere)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        return 0.0
    return 0.0


def free_gb() -> float:
    """Memory the machine can still hand out, in GB (Linux ``MemAvailable``; infinity elsewhere)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        return float("inf")
    return float("inf")


def seed_everything(seed: int) -> None:
    """Seeds Python, numpy and torch (all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
