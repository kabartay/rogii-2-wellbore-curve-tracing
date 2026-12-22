"""RowNet smoke run on the Mac (MPS): train on b12 wells outside val60, decode val60, score. Not a result.

Checks that the pieces work together and that the network learns at all before any Kaggle GPU time is spent. The
real network trains on b01-b11 in a kernel; b12 is the validation batch, so this run's val60 score says only
whether the pipeline produces sensible curves. Outputs (network, timings) go to ``runs/rownet-smoke/``, not git.

Usage: .venv/bin/python scripts/models/rownet_smoke.py [train wells] [steps] [val wells]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.domain.curves import encode_curves
from wct.kernel.data import read_rgb, row_crops_of_well, train_rows
from wct.models.row_infer import predict_tracks
from wct.models.row_targets import RowCropConfig
from wct.models.row_train import RowTrainConfig
from wct.models.row_train import train_rows as fit
from wct.models.rownet import RowNet
from wct.tracing.row_stitch import stitch, strongest

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs/rownet-smoke"


def main() -> None:
    """Trains, decodes val60 and prints the score."""
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    n_val = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = sorted(annotations.well_set("val60"))[:n_val]
    table = train_rows(("b12",), str(REPO / "data/raw"))
    ids = sorted(set(table) - set(annotations.well_set("val60")))
    ids = sorted(np.random.default_rng(0).permutation(ids)[:n_train].tolist())
    cfg = RowCropConfig(per_well=4)
    t0 = time.time()
    parts = [row_crops_of_well((w, *table[w], cfg, 0, str(REPO / "data/raw"))) for w in ids]
    images = np.concatenate([p[0] for p in parts])
    targets = np.concatenate([p[1] for p in parts])
    zones = np.concatenate([p[2] for p in parts])
    curves_per_crop = np.isfinite(targets).any(axis=2).sum(axis=1)
    print(
        f"{len(images)} crops in {time.time() - t0:.0f} s; "
        f"curves per crop q50 {np.median(curves_per_crop):.0f}, max {curves_per_crop.max()}"
    )
    net = RowNet().to(device)
    print(f"device {device}, parameters {sum(p.numel() for p in net.parameters())}")
    t0 = time.time()
    epochs = max(1, -(-steps * 4 // len(images)))
    fit(net, images, targets, zones, RowTrainConfig(epochs=epochs, batch=4), device, max_steps=steps)
    print(f"trained {steps} steps in {time.time() - t0:.0f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / "rownet.pt")
    t0 = time.time()
    preds = {}
    for w in held:
        tiling, tracks = predict_tracks(net, read_rgb(layout.image_path(w)), device)
        preds[w] = encode_curves([c.curve for c in strongest(stitch(tiling, tracks))])
    print(f"decoded {len(held)} val60 wells in {time.time() - t0:.0f} s")
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=3)
    scores = [v for v in metric.score_per_well(annotations.solution(held), preds).values() if v is not None]
    print(f"val60 ({len(scores)} wells): Curve-PQ {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
