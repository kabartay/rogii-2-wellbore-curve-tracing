"""Joint re-tune of D34's cut and D38's addition threshold (OpenSpec ``joint-tune``).

D38's addition model was trained with rival features against D34's output at cut 0.50. For every cut in ``CUTS``
the rival features of the dropped parts are recomputed against the output at that cut; the addition chance is out of
fold by well (GroupKFold(5)), each fold's model trained on the cut-0.50 table and new-recall labels and applied to the
cut's features. Every (cut, addition threshold) pair is rescored; per-well scores are memoised by prediction, so wells
a change does not touch are not rescored. The pair is chosen on the tune wells (outside val60) and stored as
``<run>__wj_c<cut>_t<threshold>`` for ``python -m wct compare``.

Checks: (0.50, 0.40) reproduces D38's b12 0.8134 and (0.50, none) D34's 0.8044.

Usage: .venv/bin/python scripts/analysis/joint_tune.py <union run> <probability folder> <tr> <tm> <o> [procs]
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from miss_causes import WINDOW
from oracle_select import pipeline_selection
from sklearn.model_selection import GroupKFold
from window_add import D34Cut, added_parts
from window_context import FOLDS, _kept

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.adapters.window_add import ADD_FEATURE_NAMES
from wct.domain.curves import Curve, encode_curves
from wct.domain.types import FloatArray
from wct.domain.well import SolutionRow
from wct.tracing.window_features import RIVAL_FEATURE_NAMES, OutputPart, rival_features, window_parts

REPO = Path(__file__).resolve().parents[2]
CUTS = (0.40, 0.45, 0.50, 0.55, 0.60)
ADDS: tuple[float | None, ...] = (None, 0.30, 0.35, 0.40, 0.45, 0.50)


class MemoScorer:
    """Per-well metric scores memoised by the well's encoded prediction."""

    def __init__(self, metric: OfficialMetric, rows: list[SolutionRow], held: set[str]) -> None:
        self._metric = metric
        self._rows = {r.well_id: r for r in rows}
        self._held = held
        self._memo: dict[tuple[str, str], float | None] = {}

    def score(self, preds: dict[str, str]) -> tuple[float, float, float, dict[str, float | None]]:
        """b12, tune and val60 means and the per-well scores; only wells with a new prediction are scored."""
        keys = {w: (w, hashlib.sha1(p.encode()).hexdigest()) for w, p in preds.items()}
        todo = [w for w, k in keys.items() if k not in self._memo]
        if todo:
            got = self._metric.score_per_well([self._rows[w] for w in todo], {w: preds[w] for w in todo})
            for w in todo:
                self._memo[keys[w]] = got[w]
        scores = {w: self._memo[k] for w, k in keys.items()}
        tune = [s for w, s in scores.items() if s is not None and w not in self._held]
        val = [s for w, s in scores.items() if s is not None and w in self._held]
        allw = [s for s in scores.values() if s is not None]
        return float(np.mean(allw)), float(np.mean(tune)), float(np.mean(val)), scores


def rival_columns(
    dropped: dict[str, list[Curve]],
    chance: dict[str, FloatArray],
    output: dict[str, list[OutputPart]],
    wells: np.ndarray,
) -> FloatArray:
    """The dropped parts' rival features against ``output``, in the row order of the addition table."""
    cols = np.zeros((len(wells), len(RIVAL_FEATURE_NAMES)))
    for w in dict.fromkeys(wells.tolist()):
        parts = window_parts(dropped[w], chance[w], WINDOW)
        cols[wells == w] = rival_features(dropped[w], parts, WINDOW, output[w])
    return cols


def main() -> None:
    """Prints b12 / tune / val60 per (cut, addition threshold) and stores the pair chosen on tune."""
    run, folder = sys.argv[1], sys.argv[2]
    tr, tm, o = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    tag = f"r{round(tr * 100):03d}_m{round(tm * 100):03d}"
    t0 = time.time()
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    kept_idx = _kept(sel, tr, tm, o)
    kept = {w: [sel.curves[w][i] for i in kept_idx[w]] for w in sel.ids}
    d34 = D34Cut.load(run, tag, sel, kept)
    dropped_idx = {w: sorted(set(range(len(sel.curves[w]))) - set(kept_idx[w])) for w in sel.ids}
    dropped = {w: [sel.curves[w][i] for i in dropped_idx[w]] for w in sel.ids}
    dchance = {w: sel.chance[np.flatnonzero(sel.wells == w)][dropped_idx[w]] for w in sel.ids}
    z = np.load(REPO / "runs" / run / f"window_add_{tag}.npz")
    xa, wa, ca, ka = z["x"], z["wells"], z["curve"], z["window"]
    ya = np.load(REPO / "runs" / run / f"window_add_new_{tag}.npz")["y"]
    wins = np.column_stack([ya == 1, ya == 0]).astype(np.float64)
    names = tuple(sel.names) + ADD_FEATURE_NAMES
    nr = len(RIVAL_FEATURE_NAMES)
    folds = list(GroupKFold(FOLDS).split(xa, groups=wa))
    models = [BoostedCurveScorer.train(xa[train], wins[train], names) for train, _ in folds]
    print(f"selection, D34 and addition models: {time.time() - t0:.0f} s", flush=True)
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    scorer = MemoScorer(metric, rows, held)
    best: tuple[float, float, float | None, dict[str, float | None]] | None = None
    for cut in CUTS:
        out, output = d34.output(cut)
        x = xa.copy()
        x[:, -nr:] = rival_columns(dropped, dchance, output, wa)
        if cut == 0.5:
            assert np.allclose(x[:, -nr:], xa[:, -nr:]), "rival features at cut 0.50 differ from the cache"
        qa = np.zeros(len(x))
        for model, (_, test) in zip(models, folds, strict=True):
            qa[test] = model.chance_paired(x[test])
        for t in ADDS:
            preds = {
                w: encode_curves(
                    out[w] + ([] if t is None else added_parts(dropped[w], ca[wa == w], ka[wa == w], qa[wa == w], t))
                )
                for w in sel.ids
            }
            allw, tune, val, scores = scorer.score(preds)
            label = "none" if t is None else f"{t:.2f}"
            print(
                f"  cut {cut:.2f} add {label}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  "
                f"({time.time() - t0:.0f} s)",
                flush=True,
            )
            if t is not None and (best is None or tune > best[0]):
                best = (tune, cut, t, scores)
    assert best is not None
    _, cut, t, scores = best
    assert t is not None
    name = f"{run}__wj_c{round(cut * 100):03d}_t{round(t * 100):03d}"
    store = JsonRunStore(REPO / "runs")
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen cut {cut} add {t}: stored as run {name} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
