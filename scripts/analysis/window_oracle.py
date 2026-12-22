"""Window-level oracle on D33's selection (IDEAS K2b, OpenSpec ``window-selection``): is cutting per window worth it?

D33 keeps whole curves (per-source thresholds, then twin suppression; ``source_thresholds.source_keep``). The metric
scores every 1,600-row window on its own, so a curve can be kept in some windows and cut out of others
(``Curve.within_windows``). With the metric's own per-window pairing of the KEPT curves
(``spurious.curve_window_labels``), three selections are rescored and stored as ``<run>__wo_<name>``:

- ``kept``: D33's selection as it is (reproduces its stored scores).
- ``never``: kept curves the metric pairs in no window removed (the best a whole-curve filter of the kept set does).
- ``cut``: every kept curve cut down to the windows in which the metric pairs it (the best a per-window filter of
  the kept set does).

Labels come from the kept set with every kept curve present, so removing parts can change other pairings; the
oracles are a guide, not exact bounds.

Usage: .venv/bin/python scripts/analysis/window_oracle.py <union run> <probability folder> <tr> <tm> <o> [procs]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
from miss_causes import WINDOW, _load_metric
from oracle_select import pipeline_selection
from source_thresholds import source_keep
from spurious import curve_window_labels

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.domain.curves import Curve, encode_curves

REPO = Path(__file__).resolve().parents[2]
_STATE: dict[str, Any] = {}


def _init() -> None:
    _STATE["metric"] = _load_metric()


def _labels(args: tuple[str, str, str, str]) -> tuple[str, dict[int, list[tuple[int, bool]]]]:
    well, gt, pred, zone = args
    return well, dict(curve_window_labels(_STATE["metric"], gt, pred, zone))


def cut_to_paired(curves: list[Curve], labels: dict[int, list[tuple[int, bool]]]) -> list[Curve]:
    """Every curve cut down to the windows in which it is paired; curves left empty are dropped.

    Args:
        curves: One well's kept curves.
        labels: Per curve index, ``(window, paired)`` of the scored windows it enters.

    Returns:
        The cut curves, in order.
    """
    out = []
    for i, c in enumerate(curves):
        cut = c.within_windows({k for k, paired in labels.get(i, []) if paired}, WINDOW)
        if cut is not None:
            out.append(cut)
    return out


def main() -> None:
    """Prints b12 / tune / val60 for the three selections and the per-window counts of the kept curves."""
    run, folder = sys.argv[1], sys.argv[2]
    tr, tm, o = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    col = sel.names.index("src_rownet")
    kept: dict[str, list[Curve]] = {}
    for w in sel.ids:
        on = sel.wells == w
        idx = source_keep(sel.chance[on], sel.x[on, col] > 0.5, sel.cover[w], tr, tm, o)
        kept[w] = [sel.curves[w][i] for i in idx]
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    tasks = [(r.well_id, r.curves, encode_curves(kept[r.well_id]), r.zone) for r in rows]
    with mp.Pool(procs, initializer=_init) as pool:
        labels = dict(pool.imap(_labels, tasks, chunksize=2))
    pairs = [p for lab in labels.values() for ws in lab.values() for _, p in ws]
    n_kept = sum(len(v) for v in kept.values())
    never = {w: [c for i, c in enumerate(kept[w]) if not any(p for _, p in labels[w].get(i, []))] for w in sel.ids}
    print(
        f"{run} at rownet {tr} mask {tm} o {o}: kept {n_kept} curves in {len(pairs)} scored curve-windows, "
        f"paired {sum(pairs)}, unpaired {len(pairs) - sum(pairs)}; never paired {sum(len(v) for v in never.values())}",
        flush=True,
    )
    selections = {
        "kept": kept,
        "never": {w: [c for c in kept[w] if all(c is not d for d in never[w])] for w in sel.ids},
        "cut": {w: cut_to_paired(kept[w], labels[w]) for w in sel.ids},
    }
    store = JsonRunStore(REPO / "runs")
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    for name, chosen in selections.items():
        scores = metric.score_per_well(rows, {w: encode_curves(cs) for w, cs in chosen.items()})
        tune = float(np.mean([v for w, v in scores.items() if v is not None and w not in held]))
        val = float(np.mean([v for w, v in scores.items() if v is not None and w in held]))
        allw = float(np.mean([v for v in scores.values() if v is not None]))
        stored = f"{run}__wo_{name}"
        (REPO / "runs" / stored).mkdir(exist_ok=True)
        store.save_scores(stored, scores)
        print(f"  {name:6s} b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  (run {stored})", flush=True)


if __name__ == "__main__":
    main()
