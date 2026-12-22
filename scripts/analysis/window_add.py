"""Per-window addition of dropped candidates after D34's cut (IDEAS K3, OpenSpec ``window-add``).

1. D33's selection and D34's out-of-fold cut of it (``window_context.out_of_fold`` on D34's cached part table, cut at
   ``--cut``, default 0.50): the output parts per well and their chances.
2. Every candidate D33 drops, per depth window it reaches: its curve-table row, ``window_parts`` features (among the
   dropped candidates), evidence and density (``window_context``'s), and ``rival_features`` against D34's output
   parts. Label: the metric's pairing of the part with D34's output and all dropped candidates present (unscored
   windows -1). Cached in ``runs/<run>/window_add_r<tr>_m<tm>.npz``.
3. Addition classifier out of fold by well (GroupKFold(5)); for each threshold every dropped candidate's parts at or
   above it are added to D34's output and the run is rescored; ``none`` adds nothing and must reproduce D34. The
   threshold is chosen outside val60 and stored as ``<run>__wa_t<threshold>`` for ``python -m wct compare``.
   With ``--labels new`` a part is labelled paired only if it pairs an annotated curve that D34's output alone leaves
   unpaired in that window (new recall); a part that takes the pair of an output part (a twin) is labelled unpaired.
   Cached in ``runs/<run>/window_add_new_r<tr>_m<tm>.npz``; stored runs are then ``<run>__wan_t<threshold>``.
4. With ``--save`` (or ``--save-only``, from the caches alone): the addition model trained on every scored part is
   written to ``runs/models/<run>__add[_new]_r<tr>_m<tm>.pkl``.

Usage: .venv/bin/python scripts/analysis/window_add.py <union run> <probability folder> <tr> <tm> <o> [procs]
       [--labels new] [--save | --save-only]
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from curve_classifier import _table
from miss_causes import WINDOW, _load_metric
from oracle_select import pipeline_selection
from sklearn.metrics import roc_auc_score
from spurious import curve_window_labels, curve_window_matches
from window_context import _kept, out_of_fold

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.images import PngProbabilities
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.adapters.row_tracks import row_sources_from_settings
from wct.adapters.window_add import ADD_FEATURE_NAMES
from wct.domain.curves import Curve, encode_curves
from wct.domain.types import FloatArray
from wct.tracing.window_features import (
    DENSITY_FEATURE_NAMES,
    EVIDENCE_FEATURE_NAMES,
    RIVAL_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    OutputPart,
    WindowParts,
    cut_curves,
    density_features,
    evidence_features,
    rival_features,
    window_parts,
)

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
_STATE: dict[str, Any] = {}

Task = tuple[str, list[Curve], FloatArray, list[Curve], FloatArray, list[int], list[OutputPart]]


@dataclass(frozen=True)
class D34Cut:
    """D34's out-of-fold part chances over D33's kept curves; ``output`` cuts them at a threshold."""

    kept: dict[str, list[Curve]]
    parts: dict[str, WindowParts]
    chance: dict[str, FloatArray]

    @classmethod
    def load(cls, run: str, tag: str, sel: Any, kept: dict[str, list[Curve]]) -> D34Cut:
        """From D34's cached part table ``window_table_<tag>.npz``; chances out of fold by well."""
        z = np.load(REPO / "runs" / run / f"window_table_{tag}.npz")
        x, y, wells, curve, window = z["x"], z["y"], z["wells"], z["curve"], z["window"]
        windows = np.column_stack([y == 1, y == 0]).astype(np.float64)
        q = out_of_fold(x, windows, wells, tuple(sel.names) + WINDOW_FEATURE_NAMES)
        feats = x[:, -len(WINDOW_FEATURE_NAMES) :]
        parts, chance = {}, {}
        for w in sel.ids:
            on = wells == w
            parts[w] = WindowParts(curve[on], window[on], feats[on])
            chance[w] = q[on]
        return cls(kept, parts, chance)

    def output(self, cut: float) -> tuple[dict[str, list[Curve]], dict[str, list[OutputPart]]]:
        """Per well: the cut curves and their output parts (window, part, chance) at ``cut``."""
        out: dict[str, list[Curve]] = {}
        output: dict[str, list[OutputPart]] = {}
        for w, parts in self.parts.items():
            q = self.chance[w]
            out[w] = cut_curves(self.kept[w], parts, q, cut, WINDOW)
            split = [c.by_window(WINDOW) for c in self.kept[w]]
            output[w] = [
                OutputPart(int(k), split[int(i)][int(k)], float(c))
                for i, k, c in zip(parts.curve, parts.window, q, strict=True)
                if c >= cut
            ]
        return out, output


def added_parts(
    dropped: list[Curve], curve: np.ndarray, window: np.ndarray, chance: FloatArray, threshold: float
) -> list[Curve]:
    """One well's dropped candidates restricted to their windows whose addition chance is at least ``threshold``."""
    added = []
    on = chance >= threshold
    for i in np.unique(curve[on]):
        keep = set(window[on & (curve == i)].tolist())
        part = dropped[int(i)].within_windows(keep, WINDOW)
        if part is not None:
            added.append(part)
    return added


def _init(settings: dict[str, object], folder: str) -> None:
    """Worker state: the metric, the run's RowNet decoding and the mask network's maps."""
    _STATE["metric"] = _load_metric()
    _STATE["rows"] = row_sources_from_settings(settings)
    _STATE["probs"] = PngProbabilities(Path(folder))


def _features(task: Task) -> tuple[str, np.ndarray, np.ndarray, FloatArray]:
    """One well's dropped-candidate parts: curve index, window index and window / evidence / density / rival."""
    well, dropped, chance, candidates, chances, dropped_index, output = task
    parts = window_parts(dropped, chance, WINDOW)
    if len(parts.curve) == 0:
        n = len(WINDOW_FEATURE_NAMES + EVIDENCE_FEATURE_NAMES + DENSITY_FEATURE_NAMES + RIVAL_FEATURE_NAMES)
        return well, parts.curve, parts.window, np.zeros((0, n))
    rows = _STATE["rows"].presence_rows(well, dropped)
    ev = evidence_features(dropped, parts, WINDOW, _STATE["probs"].probability(well), rows)
    de = density_features(dropped, parts, WINDOW, candidates, chances, dropped_index)
    rv = rival_features(dropped, parts, WINDOW, output)
    return well, parts.curve, parts.window, np.hstack([parts.features, ev, de, rv])


def _labels(task: tuple[str, str, str, str, int]) -> tuple[str, dict[tuple[int, int], bool]]:
    """Per (dropped index, window): paired with D34's output (the first ``n_out`` curves) and all dropped present."""
    well, gt, pred, zone, n_out = task
    lab = curve_window_labels(_STATE["metric"], gt, pred, zone)
    return well, {(i - n_out, k): p for i, wins in lab.items() if i >= n_out for k, p in wins}


def _new_labels(task: tuple[str, str, str, str, str, int]) -> tuple[str, dict[tuple[int, int], bool]]:
    """Per (dropped index, window): paired with an annotated curve that the output alone leaves unpaired."""
    well, gt, out_pred, pred, zone, n_out = task
    taken: dict[int, set[int]] = {}
    for wins in curve_window_matches(_STATE["metric"], gt, out_pred, zone).values():
        for k, g in wins:
            if g >= 0:
                taken.setdefault(k, set()).add(g)
    lab = curve_window_matches(_STATE["metric"], gt, pred, zone)
    return well, {
        (i - n_out, k): g >= 0 and g not in taken.get(k, set())
        for i, wins in lab.items()
        if i >= n_out
        for k, g in wins
    }


def _score(
    metric: OfficialMetric, rows: list[Any], preds: dict[str, str], held: set[str]
) -> tuple[float, float, float, dict[str, float | None]]:
    """b12, tune and val60 means and the per-well scores."""
    scores = metric.score_per_well(rows, preds)
    tune = float(np.mean([s for w, s in scores.items() if s is not None and w not in held]))
    val = float(np.mean([s for w, s in scores.items() if s is not None and w in held]))
    allw = float(np.mean([s for s in scores.values() if s is not None]))
    return allw, tune, val, scores


def main() -> None:
    """Prints AUC and b12 / tune / val60 per threshold; stores the chosen threshold's scores."""
    new = "--labels" in sys.argv and sys.argv[sys.argv.index("--labels") + 1] == "new"
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a != "new"]
    run, folder = args[0], args[1]
    tr, tm, o = float(args[2]), float(args[3]), float(args[4])
    procs = int(args[5]) if len(args) > 5 else 3
    cut = 0.5
    tag = f"r{round(tr * 100):03d}_m{round(tm * 100):03d}"
    if "--save-only" in sys.argv:
        save_only(run, folder, tag, new)
        return
    t0 = time.time()
    store = JsonRunStore(REPO / "runs")
    sel = pipeline_selection(run, folder, 0.2, o, procs)
    kept_idx = _kept(sel, tr, tm, o)
    kept = {w: [sel.curves[w][i] for i in kept_idx[w]] for w in sel.ids}
    out, output = D34Cut.load(run, tag, sel, kept).output(cut)
    dropped_idx = {w: sorted(set(range(len(sel.curves[w]))) - set(kept_idx[w])) for w in sel.ids}
    dropped = {w: [sel.curves[w][i] for i in dropped_idx[w]] for w in sel.ids}
    print(
        f"selection and D34 cut: {time.time() - t0:.0f} s; dropped candidates {sum(len(v) for v in dropped.values())}",
        flush=True,
    )
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    held = set(annotations.well_set("val60"))
    rows = annotations.solution(sel.ids)
    cache = REPO / "runs" / run / f"window_add_{tag}.npz"
    if cache.exists():
        zc = np.load(cache)
        xa, ya, wa, ca, ka = zc["x"], zc["y"], zc["wells"], zc["curve"], zc["window"]
    else:
        tasks: list[Task] = []
        for w in sel.ids:
            on = np.flatnonzero(sel.wells == w)
            dc = sel.chance[on][dropped_idx[w]]
            tasks.append((w, dropped[w], dc, sel.curves[w], sel.chance[on], dropped_idx[w], output[w]))
        label_tasks = [
            (r.well_id, r.curves, encode_curves(out[r.well_id] + dropped[r.well_id]), r.zone, len(out[r.well_id]))
            for r in rows
        ]
        with mp.Pool(procs, initializer=_init, initargs=(store.settings(run), folder)) as pool:
            got = {w: (c, k, f) for w, c, k, f in pool.imap(_features, tasks, chunksize=1)}
            print(f"features: {time.time() - t0:.0f} s", flush=True)
            labels = dict(pool.imap(_labels, label_tasks, chunksize=1))
        print(f"labels: {time.time() - t0:.0f} s", flush=True)
        xs, ys, ws, cs, ks = [], [], [], [], []
        for w in sel.ids:
            c, k, f = got[w]
            on = np.flatnonzero(sel.wells == w)[dropped_idx[w]]
            xs.append(np.hstack([sel.x[on][c], f]) if len(c) else np.zeros((0, sel.x.shape[1] + f.shape[1])))
            ys.append([float(labels[w][(i, j)]) if (i, j) in labels[w] else -1.0 for i, j in zip(c, k, strict=True)])
            ws.extend([w] * len(c))
            cs.append(c)
            ks.append(k)
        xa, ya, wa = np.vstack(xs), np.concatenate(ys), np.array(ws)
        ca, ka = np.concatenate(cs), np.concatenate(ks)
        np.savez_compressed(cache, x=xa, y=ya, wells=wa, curve=ca, window=ka)
    if new:
        cache_new = REPO / "runs" / run / f"window_add_new_{tag}.npz"
        if cache_new.exists():
            ya = np.load(cache_new)["y"]
        else:
            new_tasks = [
                (
                    r.well_id,
                    r.curves,
                    encode_curves(out[r.well_id]),
                    encode_curves(out[r.well_id] + dropped[r.well_id]),
                    r.zone,
                    len(out[r.well_id]),
                )
                for r in rows
            ]
            with mp.Pool(procs, initializer=_init, initargs=(store.settings(run), folder)) as pool:
                got_new = dict(pool.imap(_new_labels, new_tasks, chunksize=1))
            ya = np.array(
                [
                    float(got_new[w][(int(i), int(k))]) if (int(i), int(k)) in got_new[w] else -1.0
                    for w, i, k in zip(wa, ca, ka, strict=True)
                ]
            )
            np.savez_compressed(cache_new, y=ya)
        print(f"new-recall labels: {time.time() - t0:.0f} s", flush=True)
    scored = ya >= 0
    print(
        f"{run}: {len(ya)} dropped parts, {int(scored.sum())} scored, paired {int((ya == 1).sum())}, "
        f"unpaired {int((ya == 0).sum())}",
        flush=True,
    )
    names = tuple(sel.names) + ADD_FEATURE_NAMES
    wins = np.column_stack([ya == 1, ya == 0]).astype(np.float64)
    qa = out_of_fold(xa, wins, wa, names)
    print(f"  AUC of paired on scored dropped parts: {roc_auc_score(ya[scored], qa[scored]):.4f}", flush=True)
    for t in (0.3, 0.5, 0.7, 0.9):
        on = scored & (qa >= t)
        print(f"  at >= {t}: {int(on.sum())} scored parts, {ya[on].mean() if on.any() else 0:.3f} paired", flush=True)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    allw, tune, val, _ = _score(metric, rows, {w: encode_curves(out[w]) for w in sel.ids}, held)
    print(f"  add none: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
    best: tuple[float, float, dict[str, float | None]] | None = None
    for t in THRESHOLDS:
        preds = {
            w: encode_curves(out[w] + added_parts(dropped[w], ca[wa == w], ka[wa == w], qa[wa == w], t))
            for w in sel.ids
        }
        allw, tune, val, scores = _score(metric, rows, preds, held)
        print(f"  add from {t:.2f}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
        if best is None or tune > best[0]:
            best = (tune, t, scores)
    assert best is not None
    _, t, scores = best
    name = f"{run}__{'wan' if new else 'wa'}_t{round(t * 100):03d}"
    (REPO / "runs" / name).mkdir(exist_ok=True)
    store.save_scores(name, scores)
    print(f"chosen {t}: stored as run {name} ({time.time() - t0:.0f} s)", flush=True)
    if "--save" in sys.argv:
        save_model(run, tag, new, xa, wins, names)


def save_model(run: str, tag: str, new: bool, x: FloatArray, windows: FloatArray, names: tuple[str, ...]) -> None:
    """Trains the addition model on every scored part and writes it to ``runs/models``."""
    path = REPO / "runs/models" / f"{run}__add{'_new' if new else ''}_{tag}.pkl"
    BoostedCurveScorer.train(x, windows, names).save(path)
    print(f"addition model: {path}")


def save_only(run: str, folder: str, tag: str, new: bool) -> None:
    """``--save-only``: the model from the cached part table and labels, without the selection or the sweep."""
    x = np.load(REPO / "runs" / run / f"window_add_{tag}.npz")["x"]
    y = np.load(REPO / "runs" / run / f"window_add{'_new' if new else ''}_{tag}.npz")["y"]
    names = _table(run, folder)[1] + ADD_FEATURE_NAMES
    save_model(run, tag, new, x, np.column_stack([y == 1, y == 0]).astype(np.float64), names)


if __name__ == "__main__":
    main()
