"""Builds the metric's compiled kernel for this machine from the published ``metric_native.rs``."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from wct.domain.errors import ConfigurationError

LIBRARY_NAME = "libwells_metric_native" + (".dylib" if sys.platform == "darwin" else ".so")


def build_native_metric(source: Path, out_dir: Path) -> Path:
    """Compiles ``metric_native.rs`` into a C-ABI shared library with ``rustc``.

    Args:
        source: Path of ``metric_native.rs``.
        out_dir: Folder of the library.

    Returns:
        The library path.

    Raises:
        ConfigurationError: If ``rustc`` is missing or the build fails.
    """
    rustc = shutil.which("rustc")
    if rustc is None:
        raise ConfigurationError("rustc not found; install Rust to build the native metric")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / LIBRARY_NAME
    cmd = [rustc, "--edition", "2021", "-C", "opt-level=3", "--crate-type", "cdylib", str(source), "-o", str(target)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ConfigurationError(f"rustc failed on {source}: {result.stderr.strip()[-500:]}")
    return target
