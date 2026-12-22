"""Per-window means of pairs, missed and spurious curves for a scored run (the metric's ``details=True``).

Usage: .venv/bin/python scripts/analysis/run_breakdown.py <run>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    """Prints the mean score, pairs, missed and spurious per window, and score quantiles over wells."""
    run = sys.argv[1]
    layout = DataLayout(REPO / "data" / "raw")
    traced = JsonRunStore(REPO / "runs").traced(run)
    rows = CsvAnnotations(layout).solution(sorted(traced))
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build" / "native" / LIBRARY_NAME, n_jobs=3)
    sol = pd.DataFrame(
        {"id": [r.well_id for r in rows], "curves": [r.curves for r in rows], "zone": [r.zone for r in rows]}
    )
    sol["Usage"] = "Public"
    sub = pd.DataFrame({"id": sol["id"], "curves": [traced[w].curves for w in sol["id"]]})
    details = metric._module.score_per_well(sol, sub, "id", details=True, n_jobs=3)
    table = np.array([v for v in details.values() if v is not None], dtype=float)
    score, pairs, missed, spurious = table.mean(axis=0)
    print(
        f"{run}: {len(table)} wells; per window: score {score:.4f}, pairs {pairs:.2f}, missed {missed:.2f}, "
        f"spurious {spurious:.2f}"
    )
    q = np.quantile(table[:, 0], [0.1, 0.25, 0.5, 0.75, 0.9])
    print("well score quantiles 10/25/50/75/90%:", " ".join(f"{v:.3f}" for v in q))


if __name__ == "__main__":
    main()
