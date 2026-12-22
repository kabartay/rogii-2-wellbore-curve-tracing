"""Census of the annotation files: curves, gaps, zones and limit-breaking traces per batch.

Usage: .venv/bin/python scripts/analysis/annotation_census.py [batch ...]   (default: all 12)
Prints one table row per batch and the overall line; numbers go into docs/DATA.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wct.domain.curves import parse_curves
from wct.domain.limits import SubmissionLimits
from wct.domain.zone import Zone

DATA = Path(__file__).resolve().parents[2] / "data" / "raw"


def census(batch: str) -> dict[str, float]:
    """Summary numbers of one batch."""
    frame = pd.read_csv(DATA / f"train_curves_{batch}.csv", dtype={"id": str})
    limit = SubmissionLimits().max_piece_length
    curves_per_well, pieces, rects, spans, too_long, over_300, empty = [], [], [], [], 0, 0, 0
    for row in frame.itertuples():
        well_id = str(row.id)
        curves = parse_curves(row.curves, well_id)
        zone = Zone.parse(row.zone, well_id)
        curves_per_well.append(len(curves))
        empty += not curves
        over_300 += len(curves) > 300
        pieces += [len(c.pieces) for c in curves]
        rects.append(len(zone.rects))
        lo, hi = zone.y_range
        spans.append(hi - lo)
        too_long += any(c.longest_piece > limit for c in curves)
    return {
        "wells": len(frame),
        "no_curve": empty,
        "curves_median": float(np.median(curves_per_well)),
        "curves_p95": float(np.percentile(curves_per_well, 95)),
        "curves_max": max(curves_per_well),
        "over_300": over_300,
        "share_with_gap": float(np.mean([p > 1 for p in pieces])),
        "zone_rects_median": float(np.median(rects)),
        "zone_rows_median": float(np.median(spans)),
        "piece_over_limit": too_long,
    }


def main() -> None:
    """Prints the census table."""
    batches = sys.argv[1:] or [f"b{b:02d}" for b in range(1, 13)]
    rows = {b: census(b) for b in batches}
    table = pd.DataFrame(rows).T
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    over = int(table["piece_over_limit"].sum())
    print("total wells", int(table["wells"].sum()), "| wells with a piece over the limit", over)


if __name__ == "__main__":
    main()
