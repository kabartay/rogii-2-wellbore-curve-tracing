"""Screen twin suppression on a union run (OpenSpec ``row-union`` 2.2): out-of-fold chances, then ``suppress_twins``.

The chances are ``curve_classifier.py``'s out-of-fold predictions on the run's cached curve table (same folds, same
model); the cover between sources is ``twin_cover_from_settings`` of the run, the code ``select-submit`` runs. For
every threshold and overlap the kept curves are rescored with the official metric; the setting is chosen on the b12
wells outside val60, its per-well scores are stored as ``<run>__nms_t<t>_o<o>`` for ``python -m wct compare``.

Usage: .venv/bin/python scripts/analysis/union_screen.py <union run> <probability folder> [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
from curve_classifier import _table, out_of_fold

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_tables import twin_cover_from_settings
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.application.selection import suppress_twins
from wct.domain.curves import encode_curves, parse_curves

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.20, 0.25, 0.30)
OVERLAPS = (0.5, 0.7)
_STATE: dict[str, Any] = {}


def _init(settings: dict[str, Any]) -> None:
    _STATE["twins"] = twin_cover_from_settings(settings)


def _cover(args: tuple[str, str]) -> tuple[str, np.ndarray]:
    well, text = args
    return well, _STATE["twins"].cover(well, parse_curves(text, well))


def main() -> None:
    """Prints rescored b12 / tune / val60 per setting and stores the chosen setting's per-well scores."""
    run, folder = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    store = JsonRunStore(REPO / "runs")
    z = np.load(REPO / "runs" / run / "curve_table.npz")
    x, y, wells = z["x"], z["y"], z["wells"]
    p = out_of_fold(x, y, wells, _table(run, folder)[1])
    traced = store.traced(run)
    ids = sorted(traced)
    with mp.Pool(procs, initializer=_init, initargs=(store.settings(run),)) as pool:
        cover = dict(pool.imap(_cover, [(w, traced[w].curves) for w in ids], chunksize=4))
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(ids)
    curves = {w: parse_curves(traced[w].curves, w) for w in ids}
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    best: tuple[float, float, float, dict[str, float | None]] | None = None
    for t in THRESHOLDS:
        for o in OVERLAPS:
            preds = {
                w: encode_curves([curves[w][i] for i in suppress_twins(p[wells == w], cover[w], t, o)]) for w in ids
            }
            scores = metric.score_per_well(rows, preds)
            tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
            val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
            allw = float(np.mean([v for v in scores.values() if v is not None]))
            print(f"  t {t:.2f} overlap {o:.1f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
            if best is None or tune > best[0]:
                best = (tune, t, o, scores)
    assert best is not None
    _, t, o, scores = best
    name = f"{run}__nms_t{round(t * 100):03d}_o{round(o * 100):03d}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen t {t} overlap {o}: stored as run {name}")


if __name__ == "__main__":
    main()
