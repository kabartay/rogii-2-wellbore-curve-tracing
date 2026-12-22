"""Screen snapping kept curves to their ink (OpenSpec ``row-snap``, IDEAS R5) on a union run's selection.

The selection is ``union_screen.py``'s at a fixed threshold and overlap (same out-of-fold chances and twin cover).
Every kept curve, or only those from RowNet (feature ``src_rownet``), is snapped with ``wct.tracing.snap`` within
each window; every variant is rescored with the official metric. The variant is chosen on the b12 wells outside
val60 and its per-well scores are stored as ``<run>__nms_t<t>_o<o>__snap_w<w>_<scope>`` for ``python -m wct compare``.

Usage: .venv/bin/python scripts/analysis/snap_screen.py <union run> <probability folder> <t> <o> [procs]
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
from wct.adapters.images import TiffImages
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.application.selection import suppress_twins
from wct.domain.curves import Curve, encode_curves, parse_curves
from wct.tracing.snap import snap_curve

REPO = Path(__file__).resolve().parents[2]
WINDOWS = (2, 4, 8)
SCOPES = ("rownet", "all")
_STATE: dict[str, Any] = {}


def _init(settings: dict[str, Any]) -> None:
    _STATE["twins"] = twin_cover_from_settings(settings)
    _STATE["images"] = TiffImages(DataLayout(REPO / "data/raw"))


def _select(args: tuple[str, str, np.ndarray, np.ndarray, float, float]) -> tuple[str, dict[str, str]]:
    """(well, {variant: encoded kept curves}) for the unsnapped selection and every window and scope."""
    well, text, p, rownet, t, o = args
    curves = parse_curves(text, well)
    keep = suppress_twins(p, _STATE["twins"].cover(well, curves), t, o)
    out = {"none": encode_curves([curves[i] for i in keep])}
    image = _STATE["images"].image(well)
    for w in WINDOWS:
        snapped = {i: snap_curve(image, curves[i], w) for i in keep}
        for scope in SCOPES:
            chosen: list[Curve] = [snapped[i] if scope == "all" or rownet[i] else curves[i] for i in keep]
            out[f"w{w}_{scope}"] = encode_curves(chosen)
    return well, out


def main() -> None:
    """Prints rescored b12 / tune / val60 per variant and stores the chosen variant's per-well scores."""
    run, folder, t, o = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    store = JsonRunStore(REPO / "runs")
    z = np.load(REPO / "runs" / run / "curve_table.npz")
    x, y, wells = z["x"], z["y"], z["wells"]
    names = _table(run, folder)[1]
    p = out_of_fold(x, y, wells, names)
    rownet = x[:, names.index("src_rownet")] > 0.5
    traced = store.traced(run)
    ids = sorted(traced)
    tasks = [(w, traced[w].curves, p[wells == w], rownet[wells == w], t, o) for w in ids]
    with mp.Pool(procs, initializer=_init, initargs=(store.settings(run),)) as pool:
        variants = dict(pool.imap(_select, tasks, chunksize=2))
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    best: tuple[float, str, dict[str, float | None]] | None = None
    for key in ["none"] + [f"w{w}_{s}" for w in WINDOWS for s in SCOPES]:
        scores = metric.score_per_well(rows, {w: variants[w][key] for w in ids})
        tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
        val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
        allw = float(np.mean([v for v in scores.values() if v is not None]))
        print(f"  {key:>10}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
        if key != "none" and (best is None or tune > best[0]):
            best = (tune, key, scores)
    assert best is not None
    _, key, scores = best
    name = f"{run}__nms_t{round(t * 100):03d}_o{round(o * 100):03d}__snap_{key}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen {key}: stored as run {name}")


if __name__ == "__main__":
    main()
