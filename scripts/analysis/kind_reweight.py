"""Selection reweighted to the test set's mix of scan kinds (screen; IDEAS K11).

Batch 12 has 13% palette and bilevel scans, the test set 38% (FINDINGS F8), and the window models are trained and their
thresholds chosen on batch 12. From the caches of a finished pipeline (``window_classifier.py``, ``window_add.py
--labels new``) this script rescores two stages, each with the model as it is and with every training part
weighted by its well's ``kind_weights``:

1. D34's cut of the kept curves, thresholds 0.2-0.6, no addition;
2. D38's addition on the unweighted cut at 0.5 (the cached rival features belong to it), thresholds 0.2-0.6.

Every per-well score goes to ``runs/<run>/kind_reweight.json``; ``kind_reweight_report.py`` reads it.

Usage: .venv/bin/python scripts/analysis/kind_reweight.py <union run> <probability folder> <tr> <tm> <o> [procs]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from oracle_select import pipeline_selection
from window_add import D34Cut, added_parts
from window_context import _kept, out_of_fold

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.images import TiffImages
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.window_add import ADD_FEATURE_NAMES
from wct.domain.curves import encode_curves
from wct.domain.stats import kind_weights
from wct.tracing.window_features import WINDOW_FEATURE_NAMES, WindowParts

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6)
CUT = 0.5


def main() -> None:
    """Runs both sweeps and writes the per-well scores."""
    run, folder = sys.argv[1], sys.argv[2]
    tr, tm, o = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    tag = f"r{round(tr * 100):03d}_m{round(tm * 100):03d}"
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    kept_idx = _kept(sel, tr, tm, o)
    kept = {w: [sel.curves[w][i] for i in kept_idx[w]] for w in sel.ids}
    dropped = {w: [c for i, c in enumerate(sel.curves[w]) if i not in set(kept_idx[w])] for w in sel.ids}
    layout = DataLayout(REPO / "data/raw")
    images = TiffImages(layout)
    kinds = {w: images.kind(w).value for w in sel.ids}
    weight = kind_weights(kinds, (images.kind(w).value for w in layout.test_ids()))
    rows = CsvAnnotations(layout).solution(sel.ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    result: dict[str, object] = {"kinds": kinds, "weights": weight, "scores": {}}
    scores: dict[str, dict[str, float | None]] = result["scores"]  # type: ignore[assignment]

    z = np.load(REPO / "runs" / run / f"window_table_{tag}.npz")
    x, y, wells, curve, window = z["x"], z["y"], z["wells"], z["curve"], z["window"]
    wins = np.column_stack([y == 1, y == 0]).astype(np.float64)
    by_well = np.array([weight[w] for w in wells])
    names = tuple(sel.names) + WINDOW_FEATURE_NAMES
    feats = x[:, -len(WINDOW_FEATURE_NAMES) :]
    cuts: dict[str, D34Cut] = {}
    for label, w8 in (("plain", wins), ("weighted", wins * by_well[:, None])):
        q = out_of_fold(x, w8, wells, names)
        parts = {w: WindowParts(curve[wells == w], window[wells == w], feats[wells == w]) for w in sel.ids}
        cuts[label] = D34Cut(kept, parts, {w: q[wells == w] for w in sel.ids})
        for t in THRESHOLDS:
            out, _ = cuts[label].output(t)
            scores[f"cut_{label}_{t:.1f}"] = metric.score_per_well(rows, {w: encode_curves(out[w]) for w in sel.ids})
            print(f"cut {label} {t:.1f}: {_mean(scores[f'cut_{label}_{t:.1f}']):.4f}", flush=True)

    out, _ = cuts["plain"].output(CUT)
    za = np.load(REPO / "runs" / run / f"window_add_{tag}.npz")
    xa, wa, ca, ka = za["x"], za["wells"], za["curve"], za["window"]
    ya = np.load(REPO / "runs" / run / f"window_add_new_{tag}.npz")["y"]
    wins_a = np.column_stack([ya == 1, ya == 0]).astype(np.float64)
    by_well_a = np.array([weight[w] for w in wa])
    names_a = tuple(sel.names) + ADD_FEATURE_NAMES
    for label, w8 in (("plain", wins_a), ("weighted", wins_a * by_well_a[:, None])):
        qa = out_of_fold(xa, w8, wa, names_a)
        for t in THRESHOLDS:
            preds = {
                w: encode_curves(out[w] + added_parts(dropped[w], ca[wa == w], ka[wa == w], qa[wa == w], t))
                for w in sel.ids
            }
            scores[f"add_{label}_{t:.1f}"] = metric.score_per_well(rows, preds)
            print(f"add {label} {t:.1f}: {_mean(scores[f'add_{label}_{t:.1f}']):.4f}", flush=True)
    (REPO / "runs" / run / "kind_reweight.json").write_text(json.dumps(result))
    print("done", flush=True)


def _mean(scores: dict[str, float | None]) -> float:
    return float(np.mean([s for s in scores.values() if s is not None]))


if __name__ == "__main__":
    main()
