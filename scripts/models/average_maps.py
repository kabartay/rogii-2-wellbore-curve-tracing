"""Average the probability maps of several networks (an ensemble of their outputs), well by well.

Every input folder must hold ``<id>.png`` for the same wells and shapes. The mean is rounded to uint8 and values
under the kernel's ``PROB_FLOOR`` are written as 0, as the kernel writes its own maps. Wells already written are
skipped.

Usage: .venv/bin/python scripts/models/average_maps.py <out folder> <folder> <folder> [...]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from wct.kernel.run import PROB_FLOOR

Image.MAX_IMAGE_PIXELS = None


def _average(args: tuple[Path, list[Path], str]) -> str:
    out, folders, well = args
    total: np.ndarray | None = None
    for folder in folders:
        with Image.open(folder / f"{well}.png") as im:
            a = np.asarray(im, dtype=np.uint16)
        if total is not None and a.shape != total.shape:
            raise ValueError(f"{well}: map shapes differ between {folders[0]} and {folder}")
        total = a if total is None else total + a
    assert total is not None
    mean = np.rint(total / len(folders)).astype(np.uint8)
    mean[mean < PROB_FLOOR] = 0
    tmp = out / f".{well}.png"
    Image.fromarray(mean).save(tmp, format="PNG", compress_level=1)
    tmp.replace(out / f"{well}.png")
    return well


def main() -> None:
    """Writes the averaged maps."""
    out, folders = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    wells = sorted(set.intersection(*({p.stem for p in f.glob("*.png")} for f in folders)))
    todo = [w for w in wells if not (out / f"{w}.png").exists()]
    print(f"{len(wells)} wells in all folders, {len(todo)} to do", flush=True)
    with Pool(3) as pool:
        for k, _ in enumerate(pool.imap_unordered(_average, [(out, folders, w) for w in todo]), 1):
            if k % 100 == 0:
                print(f"  {k} / {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
