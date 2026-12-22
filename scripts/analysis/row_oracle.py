"""Ceiling of the per-row curve form (IDEAS N4): annotated curves -> rows -> curves, scored with the metric.

For each row stride, every annotated curve of the well set is sampled at rows ``0, s, 2s, ...``
(``wct.domain.rows.sample_rows``) and rebuilt from those rows (``curve_from_rows``); the rebuilt curves are scored
against the annotation. This is what a perfect per-row model could reach. Also reports how many curves are present
together in a square crop (full scan width x the same number of rows), which sets the number of curve slots.
Aggregates only.

Usage: .venv/bin/python scripts/analysis/row_oracle.py <well set: val60 | b12> [strides, e.g. 2,4,8]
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
from wct.domain.rows import curve_from_rows, sample_rows

REPO = Path(__file__).resolve().parents[2]
Image.MAX_IMAGE_PIXELS = None  # competition scans; only the header is read


def main() -> None:
    """Prints the metric per stride and the curves-per-crop quantiles."""
    well_set = sys.argv[1]
    strides = [float(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "2,4,8,16").split(",")]
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    rows = annotations.solution(annotations.well_set(well_set))
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=3)
    curves = {r.well_id: parse_curves(r.curves, r.well_id) for r in rows}
    per_crop = []
    for r in rows:
        with Image.open(layout.image_path(r.well_id)) as im:
            width, height = im.size
        grid = np.arange(0.0, height, 4.0)
        present = np.array([np.isfinite(sample_rows(c, grid)) for c in curves[r.well_id]])
        crop = max(1, round(width / 4.0))
        for a in range(0, len(grid), crop):
            per_crop.append(int(present[:, a : a + crop].any(axis=1).sum()))
    q = np.percentile(per_crop, [50, 90, 99, 100])
    print(f"{well_set}: {len(rows)} wells; curves per square crop q50/q90/q99/max {q.astype(int).tolist()}")
    for s in strides:
        preds = {}
        for r in rows:
            top = max(c.y_span[1] for c in curves[r.well_id]) if curves[r.well_id] else 0.0
            grid = np.arange(0.0, top + s, s)
            rebuilt = [curve_from_rows(sample_rows(c, grid), grid) for c in curves[r.well_id]]
            preds[r.well_id] = encode_curves([c for c in rebuilt if c is not None])
        scores = [v for v in metric.score_per_well(rows, preds).values() if v is not None]
        print(f"  stride {s:g} rows: Curve-PQ {np.mean(scores):.4f} over {len(scores)} wells", flush=True)


if __name__ == "__main__":
    main()
