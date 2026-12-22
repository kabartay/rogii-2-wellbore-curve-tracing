"""Screen a curve filter (minimum length, minimum mean probability) on a stored run without re-tracing.

The filter drops whole predicted curves; this applies it to the run's stored curves and rescores with the official
metric. Thresholds are tuned on the run's wells outside ``val60`` and reported on ``val60`` as held out.

Usage: .venv/bin/python scripts/analysis/filter_screen.py <run> <probability folder> [lengths] [probs]
  (comma-separated thresholds; defaults LENGTHS, PROBS)
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.images import PngProbabilities
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.domain.curves import encode_curves, parse_curves
from wct.tracing.filters import curve_mean_probability

REPO = Path(__file__).resolve().parents[2]
LENGTHS = (0, 300, 600, 900, 1200, 1600, 2000, 3000)
PROBS = (0, 160, 180, 190, 200, 210)


def _grid(arg: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(v) for v in arg.split(",")) if arg else default


def main() -> None:
    """Prints the mean score per threshold pair on the tuning and held-out wells."""
    run, folder = sys.argv[1], Path(sys.argv[2])
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    traced = JsonRunStore(REPO / "runs").traced(run)
    held = set(annotations.well_set("val60"))
    ids = sorted(traced)
    rows = annotations.solution(ids)
    probs = PngProbabilities(folder)
    curves, features = {}, {}
    for w in ids:
        cs = parse_curves(traced[w].curves, w)
        prob = probs.probability(w)
        curves[w] = cs
        features[w] = [(c.length, curve_mean_probability(c, prob)) for c in cs]
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=4)
    results = []
    lengths = _grid(sys.argv[3] if len(sys.argv) > 3 else None, LENGTHS)
    min_probs = _grid(sys.argv[4] if len(sys.argv) > 4 else None, PROBS)
    for min_len, min_prob in itertools.product(lengths, min_probs):
        preds = {
            w: encode_curves(
                [c for c, (n, p) in zip(curves[w], features[w], strict=True) if n >= min_len and p >= min_prob]
            )
            for w in ids
        }
        scores = metric.score_per_well(rows, preds)
        tune = np.mean([v for w, v in scores.items() if v is not None and w not in held])
        test = np.mean([v for w, v in scores.items() if v is not None and w in held])
        results.append((tune, test, min_len, min_prob))
        print(f"len >= {min_len:5d}  prob >= {min_prob:3d}:  tune {tune:.4f}  val60 {test:.4f}", flush=True)
    best = max(results)
    print(f"best on tune: len >= {best[2]}, prob >= {best[3]}: tune {best[0]:.4f}, val60 {best[1]:.4f}")


if __name__ == "__main__":
    main()
