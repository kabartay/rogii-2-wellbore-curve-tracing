"""Builds a Kaggle kernel: one script embedding the shipped sources, plus its ``kernel-metadata.json``.

Shipped: ``wct/__init__.py``, ``wct/domain``, ``wct/models``, ``wct/kernel`` as a deterministic tar (sorted, zero
mtimes), base64 in the script; the script prints and records the tar's sha256 and the git commit.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

from wct.domain.errors import ConfigurationError
from wct.kernel.config import KernelConfig, RowKernelConfig

SHIPPED = ("wct/__init__.py", "wct/domain", "wct/models", "wct/kernel")
DATASETS = ("asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test")
USER = "muhakabartay"

_SCRIPT = '''"""wct kernel {slug}: git {git_sha}, sources sha256 {sha256}. Built by `python -m wct build-kernel`."""
import base64
import io
import json
import sys
import tarfile

SOURCES = "{sources}"
CONFIG = json.loads(r"""{config}""")
DEST = "/tmp/wct_src"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCES))) as tar:
    tar.extractall(DEST, filter="data")
sys.path.insert(0, DEST)
from wct.kernel.{entry} import main  # noqa: E402

main(CONFIG, "{sha256}", "{git_sha}")
'''


@dataclass(frozen=True)
class KernelBuild:
    """A built kernel.

    Attributes:
        folder: Folder holding ``script.py`` and ``kernel-metadata.json`` (push it with ``kaggle kernels push -p``).
        slug: Kernel slug on Kaggle.
        sources_sha256: Hash of the embedded tar.
        git_sha: Commit the sources come from.
    """

    folder: Path
    slug: str
    sources_sha256: str
    git_sha: str


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ConfigurationError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def sources_tar(repo: Path) -> bytes:
    """Deterministic uncompressed tar of the shipped sources (no caches)."""
    files = []
    for entry in SHIPPED:
        path = repo / entry
        files += [path] if path.is_file() else sorted(p for p in path.rglob("*.py") if "__pycache__" not in p.parts)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(files):
            data = path.read_bytes()
            info = tarfile.TarInfo(str(path.relative_to(repo)))
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def build_kernel(
    repo: Path, out_root: Path, slug: str, config: KernelConfig | RowKernelConfig, allow_dirty: bool = False
) -> KernelBuild:
    """Writes ``out_root/<slug>/script.py`` and ``kernel-metadata.json``.

    Args:
        repo: Repository root.
        out_root: Parent folder of built kernels.
        slug: Kernel slug (also its title).
        config: The run's settings; its ``ENTRY`` names the kernel module whose ``main`` runs.
        allow_dirty: Build even with uncommitted changes under ``wct/`` (local tests only; never push such a build).

    Returns:
        The build.

    Raises:
        ConfigurationError: If ``wct/`` has uncommitted changes and ``allow_dirty`` is false.
    """
    if not allow_dirty and _git(repo, "status", "--porcelain", "--", "wct"):
        raise ConfigurationError("uncommitted changes under wct/; commit first (or --allow-dirty for a local test)")
    git_sha = _git(repo, "rev-parse", "--short=12", "HEAD")
    tar = sources_tar(repo)
    sha256 = hashlib.sha256(tar).hexdigest()
    folder = out_root / slug
    folder.mkdir(parents=True, exist_ok=True)
    script = _SCRIPT.format(
        slug=slug,
        entry=config.ENTRY,
        git_sha=git_sha,
        sha256=sha256,
        sources=base64.b64encode(tar).decode("ascii"),
        config=json.dumps(config.to_dict(), sort_keys=True),
    )
    (folder / "script.py").write_text(script)
    metadata = {
        "id": f"{USER}/{slug}",
        "title": slug,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": config.needs_internet(),
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(DATASETS),
        "competition_sources": [],
        "kernel_sources": [f"{USER}/{slug}" for slug in config.kernel_sources()],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return KernelBuild(folder, slug, sha256, git_sha)
