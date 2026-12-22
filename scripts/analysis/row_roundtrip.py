"""RowNet decoding with a perfect network: annotation -> crop targets -> tracks -> stitched curves -> metric.

Each crop of the scan's tiling gets the annotated curves' targets (``curve_targets``) as its slot tracks, presence 1
where a curve is present; ``stitch`` joins them across crops. The score is the ceiling of the crop layout and the
stitching (identity swaps where curves share a stroke in an overlap, curves cut at crop borders), on top of the row
form's own ceiling (``row_oracle.py``). Aggregates only.

Usage: .venv/bin/python scripts/analysis/row_roundtrip.py <well set: val60 | b12> [max_dx px]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.domain.curves import encode_curves, parse_curves
from wct.domain.rows import RowTiling
from wct.models.row_targets import curve_targets
from wct.tracing.row_stitch import StitchConfig, stitch

REPO = Path(__file__).resolve().parents[2]
Image.MAX_IMAGE_PIXELS = None  # competition scans; only the header is read


def main() -> None:
    """Prints the round-trip score and curve counts."""
    well_set = sys.argv[1]
    cfg = StitchConfig(max_dx=float(sys.argv[2])) if len(sys.argv) > 2 else StitchConfig()
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    rows = annotations.solution(annotations.well_set(well_set))
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=3)
    preds, n_true, n_pred, over = {}, 0, 0, 0
    for r in rows:
        curves = parse_curves(r.curves, r.well_id)
        with Image.open(layout.image_path(r.well_id)) as im:
            width, height = im.size
        tiling = RowTiling(width, height)
        tracks = []
        for crop in tiling.crops():
            t = curve_targets(curves, crop)
            over += int(len(t) > 32)
            tracks.append((t, np.isfinite(t).astype(np.float32)))
        decoded = stitch(tiling, tracks, cfg)
        preds[r.well_id] = encode_curves([d.curve for d in decoded])
        n_true += len(curves)
        n_pred += len(decoded)
    scores = [v for v in metric.score_per_well(rows, preds).values() if v is not None]
    print(
        f"{well_set}: round trip Curve-PQ {np.mean(scores):.4f} over {len(scores)} wells; "
        f"{n_true} annotated curves -> {n_pred} decoded; crops with more than 32 curves: {over}"
    )


if __name__ == "__main__":
    main()
