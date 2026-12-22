"""Window-level recall oracle over every union candidate (OpenSpec ``window-recall-oracle``, IDEAS K3).

D34's oracle cuts only the curves D33 keeps. Here every candidate of the union run is labelled per scored window with
all candidates present (``spurious.curve_window_labels``), then every candidate is cut down to the windows in which
the metric pairs it (``window_oracle.cut_to_paired``) and the run is rescored as ``<run>__wr_all_cut``. Against
``<run>__wo_cut`` (the kept-curve cut oracle) this is the recall the dropped candidates hold. Labels with every
candidate present let a dropped twin take the pair of a kept curve, so the counts of dropped candidates' paired
windows are a guide, not exact.

Usage: .venv/bin/python scripts/analysis/window_recall_oracle.py <union run> <probability folder> <tr> <tm> <o>
       [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from oracle_select import pipeline_selection
from source_thresholds import source_keep
from window_oracle import _init, _labels, cut_to_paired

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.domain.curves import encode_curves

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    """Prints the counts of paired windows by kept / dropped and b12 / tune / val60 of ``all_cut``."""
    run, folder = sys.argv[1], sys.argv[2]
    tr, tm, o = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    t0 = time.time()
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    col = sel.names.index("src_rownet")
    kept: dict[str, set[int]] = {}
    for w in sel.ids:
        on = sel.wells == w
        kept[w] = set(source_keep(sel.chance[on], sel.x[on, col] > 0.5, sel.cover[w], tr, tm, o))
    print(f"selection: {time.time() - t0:.0f} s", flush=True)
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    tasks = [(r.well_id, r.curves, encode_curves(sel.curves[r.well_id]), r.zone) for r in rows]
    with mp.Pool(procs, initializer=_init) as pool:
        labels = dict(pool.imap(_labels, tasks, chunksize=1))
    print(f"labels: {time.time() - t0:.0f} s", flush=True)
    counts = {"kept": [0, 0], "dropped": [0, 0]}  # paired, unpaired scored curve-windows
    dropped_curves = 0
    for w in sel.ids:
        for i, wins in labels[w].items():
            side = "kept" if i in kept[w] else "dropped"
            paired = sum(p for _, p in wins)
            counts[side][0] += paired
            counts[side][1] += len(wins) - paired
            dropped_curves += side == "dropped" and paired > 0
    print(
        f"{run} at rownet {tr} mask {tm} o {o}, every candidate present: kept curves paired / unpaired windows "
        f"{counts['kept'][0]} / {counts['kept'][1]}; dropped {counts['dropped'][0]} / {counts['dropped'][1]} "
        f"({dropped_curves} dropped curves paired somewhere)",
        flush=True,
    )
    chosen = {w: cut_to_paired(sel.curves[w], labels[w]) for w in sel.ids}
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    scores = metric.score_per_well(rows, {w: encode_curves(cs) for w, cs in chosen.items()})
    tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
    val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
    allw = float(np.mean([v for v in scores.values() if v is not None]))
    name = f"{run}__wr_all_cut"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    JsonRunStore(REPO / "runs").save_scores(name, scores)
    print(f"  all_cut b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  (run {name}; {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
