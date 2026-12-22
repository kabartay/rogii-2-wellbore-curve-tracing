"""Probability maps from a kernel's saved network, computed on this Mac (Apple GPU through MPS, else CPU).

Used when a Kaggle kernel saved ``unet.pt`` but stopped before inference (``wct-w4000`` v2 was killed after epoch
15; its epoch-14 checkpoint survived). Writes ``<out>/<id>.png`` exactly as the kernel does (same tiling and
``PROB_FLOOR``); MPS runs float32 where the kernel runs float16, so maps can differ by a level or two. Wells
already written are skipped, so a stopped run resumes.

Usage: .venv/bin/python scripts/models/predict_local.py <unet.pt> <preset> <b12|test> <out folder>
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from PIL import Image

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.kernel.config import PRESETS, KernelConfig
from wct.kernel.data import read_rgb
from wct.kernel.run import PROB_FLOOR
from wct.models.infer import predict_probability
from wct.models.unet import UNet

REPO = Path(__file__).resolve().parents[2]
Image.MAX_IMAGE_PIXELS = None


def main() -> None:
    """Writes the maps of one well set."""
    weights, preset, well_set, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    layout = DataLayout(REPO / "data/raw")
    ids = layout.test_ids() if well_set == "test" else CsvAnnotations(layout).well_set(well_set)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = PRESETS[preset]
    if not isinstance(config, KernelConfig):
        raise SystemExit(f"{preset} is not a U-Net preset")
    net = UNet(config.channels)
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    net = net.to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    todo = [w for w in ids if not (out / f"{w}.png").exists()]
    print(f"{len(ids)} wells, {len(todo)} to do on {device}", flush=True)
    start = time.time()
    with torch.inference_mode():
        for k, w in enumerate(todo):
            prob = predict_probability(net, read_rgb(layout.image_path(w)), device)
            prob[prob < PROB_FLOOR] = 0
            tmp = out / f".{w}.png"
            Image.fromarray(prob).save(tmp, format="PNG", compress_level=1)
            tmp.replace(out / f"{w}.png")
            if (k + 1) % 25 == 0:
                rate = (time.time() - start) / (k + 1)
                print(f"  {k + 1} / {len(todo)}; {rate:.1f} s per well", flush=True)
    print(f"done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
