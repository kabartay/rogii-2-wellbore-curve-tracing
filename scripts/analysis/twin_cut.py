"""Screen of cutting shared stretches from D38's output (IDEAS K7, OpenSpec ``twin-cut``).

D38's output on b12 is rebuilt as per-window pieces with their chances: D34's output parts at cut 0.50 (part chance,
out of fold) and D38's added parts from 0.40 (addition chance, out of fold, new-recall labels). In every depth
window ``cut_shared_stretches`` cuts, from each piece, the stretches it shares with a likelier piece of the window.
Ranks: ``part`` orders by the chances as they are; ``output_first`` puts every D34 output part above every added
part. Every (rank, tol, min_run) is rescored with per-well memo, the best on the tune wells is stored as
``<run>__tc_<rank>_tol<tol>_r<min_run>`` for ``python -m wct compare``.

Check: without the cut the pieces reproduce D38's b12 0.8134.

Usage: .venv/bin/python scripts/analysis/twin_cut.py <union run> <probability folder> <tr> <tm> <o> [procs]
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
from joint_tune import MemoScorer
from miss_causes import WINDOW
from oracle_select import pipeline_selection
from window_add import D34Cut
from window_context import _kept, out_of_fold

from wct.adapters.annotations import CsvAnnotations
from wct.adapters.layout import DataLayout
from wct.adapters.metric import OfficialMetric
from wct.adapters.native_metric import LIBRARY_NAME
from wct.adapters.results import JsonRunStore
from wct.adapters.window_add import ADD_FEATURE_NAMES
from wct.domain.curves import Curve, encode_curves
from wct.domain.types import FloatArray
from wct.tracing.shared_cut import cut_shared_stretches

REPO = Path(__file__).resolve().parents[2]
CUT, ADD = 0.5, 0.4
RANKS = ("part", "output_first")
TOLS = (4.0, 6.0)
MIN_RUNS = (20.0, 50.0, 100.0)

Piece = tuple[int, Curve, float, bool, int]  # window, part, chance, from D34's output, source curve id


def _joined(pieces: list[tuple[int, int, Curve]]) -> list[Curve]:
    """Pieces ``(source id, window, part)`` joined back into one curve per source, windows top to bottom."""
    out: dict[int, list[FloatArray]] = {}
    for src, _, part in sorted(pieces, key=lambda p: (p[0], p[1])):
        out.setdefault(src, []).extend(part.pieces)
    return [Curve.from_pieces(v) for _, v in sorted(out.items())]


def _cut_well(pieces: list[Piece], rank: str | None, tol: float, min_run: float) -> list[Curve]:
    """One well's curves after the cut in every window (``rank`` None: no cut)."""
    if rank is None:
        return _joined([(src, k, p) for k, p, _, _, src in pieces])
    left: list[tuple[int, int, Curve]] = []
    for k, group in itertools.groupby(sorted(pieces, key=lambda p: p[0]), key=lambda p: p[0]):
        g = list(group)
        chance = np.array([c + (1.0 if rank == "output_first" and out else 0.0) for _, _, c, out, _ in g])
        cut = cut_shared_stretches([p for _, p, _, _, _ in g], chance, tol, min_run)
        left.extend((src, k, c) for (_, _, _, _, src), c in zip(g, cut, strict=True) if c is not None)
    return _joined(left)


def main() -> None:
    """Prints b12 / tune / val60 per setting and stores the setting chosen on tune."""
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
    z = np.load(REPO / "runs" / run / f"window_add_{tag}.npz")
    xa, wa, ca, ka = z["x"], z["wells"], z["curve"], z["window"]
    ya = np.load(REPO / "runs" / run / f"window_add_new_{tag}.npz")["y"]
    qa = out_of_fold(
        xa, np.column_stack([ya == 1, ya == 0]).astype(np.float64), wa, tuple(sel.names) + ADD_FEATURE_NAMES
    )
    pieces: dict[str, list[Piece]] = {}
    for w in sel.ids:
        parts, q = d34.parts[w], d34.chance[w]
        split_kept = [c.by_window(WINDOW) for c in kept[w]]
        pieces[w] = [
            (int(k), split_kept[int(i)][int(k)], float(c), True, int(i))
            for i, k, c in zip(parts.curve, parts.window, q, strict=True)
            if c >= CUT and int(k) in split_kept[int(i)]
        ]
    split: dict[tuple[str, int], dict[int, Curve]] = {}
    for j in np.flatnonzero(qa >= ADD):
        w, i, k = str(wa[j]), int(ca[j]), int(ka[j])
        if (w, i) not in split:
            split[(w, i)] = sel.curves[w][dropped_idx[w][i]].by_window(WINDOW)
        part = split[(w, i)].get(k)
        if part is not None:
            pieces[w].append((k, part, float(qa[j]), False, len(kept[w]) + i))
    print(f"D38 pieces: {sum(len(v) for v in pieces.values())} ({time.time() - t0:.0f} s)", flush=True)
    layout = DataLayout(REPO / "data/raw")
    annotations = CsvAnnotations(layout)
    rows = annotations.solution(sel.ids)
    metric = OfficialMetric(layout.file("metric.py"), REPO / "build/native" / LIBRARY_NAME, n_jobs=procs)
    scorer = MemoScorer(metric, rows, set(annotations.well_set("val60")))
    allw, tune, val, _ = scorer.score({w: encode_curves(_cut_well(pieces[w], None, 0, 0)) for w in sel.ids})
    print(f"  no cut: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}", flush=True)
    best: tuple[float, str, dict[str, float | None]] | None = None
    for rank, tol, min_run in itertools.product(RANKS, TOLS, MIN_RUNS):
        preds = {w: encode_curves(_cut_well(pieces[w], rank, tol, min_run)) for w in sel.ids}
        allw, tune, val, scores = scorer.score(preds)
        name = f"{rank}_tol{round(tol)}_r{round(min_run)}"
        print(f"  {name}: b12 {allw:.4f}  tune {tune:.4f}  val60 {val:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or tune > best[0]:
            best = (tune, name, scores)
    assert best is not None
    _, name, scores = best
    stored = f"{run}__tc_{name}"
    (REPO / "runs" / stored).mkdir(exist_ok=True)
    JsonRunStore(REPO / "runs").save_scores(stored, scores)
    print(f"chosen {name}: stored as run {stored} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
