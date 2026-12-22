"""The ``select-submit`` path of D38 against the screen's assembly (OpenSpec ``window-add`` 3.1).

For the first wells of a union run, ``SelectJob`` with the stored curve, window and addition models (features computed
from the scans, as ``select-submit`` does) is compared with the screen's assembly of the same models over the cached
curve table (``window_add.py``: ``source_keep``, ``window_parts``, ``cut_curves``, the context features). Equal
encodings mean the production path adds exactly the parts the screen scored.

Usage: .venv/bin/python scripts/analysis/window_add_check.py <union run> <probability folder> <curve model>
       <window model> <addition model> <tr> <tm> <o> <cut> <add> [wells]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from curve_classifier import _table
from source_thresholds import source_keep

from wct.adapters.curve_model import BoostedCurveScorer
from wct.adapters.curve_tables import twin_cover_from_settings
from wct.adapters.images import PngProbabilities
from wct.adapters.results import JsonRunStore
from wct.adapters.row_tracks import row_sources_from_settings
from wct.adapters.window_add import ADD_FEATURE_NAMES, BoostedWindowAdd
from wct.adapters.window_cut import BoostedWindowCut
from wct.application.selection import SelectJob
from wct.domain.curves import SCORE_WINDOW, encode_curves, parse_curves
from wct.tracing.window_features import (
    WINDOW_FEATURE_NAMES,
    OutputPart,
    cut_curves,
    density_features,
    evidence_features,
    rival_features,
    window_parts,
)

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    """Prints, per well, whether both paths give the same curves; exits 1 if any differ."""
    run, folder, curve_model, window_model, add_model = sys.argv[1:6]
    tr, tm, o, cut_t, add_t = (float(v) for v in sys.argv[6:11])
    n = int(sys.argv[11]) if len(sys.argv) > 11 else 20
    store = JsonRunStore(REPO / "runs")
    settings = store.settings(run)
    table, names = _table(run, folder)
    scorer = BoostedCurveScorer.load(Path(curve_model), names)
    cut = BoostedWindowCut(BoostedCurveScorer.load(Path(window_model), names + WINDOW_FEATURE_NAMES), cut_t)
    rows = row_sources_from_settings(settings)
    probs = PngProbabilities(Path(folder))
    add_scorer = BoostedCurveScorer.load(Path(add_model), names + ADD_FEATURE_NAMES)
    add = BoostedWindowAdd(cut, add_scorer, add_t, rows, probs)
    twins = twin_cover_from_settings(settings)
    job = SelectJob(table, scorer, tr, twins, o, tm, names.index("src_rownet"), cut, add)
    z = np.load(REPO / "runs" / run / "curve_table.npz")
    traced = store.traced(run)
    differ = 0
    for w in sorted(traced)[:n]:
        produced = job(traced[w]).curves
        curves = parse_curves(traced[w].curves, w)
        x = z["x"][z["wells"] == w]
        chance = scorer.chance_paired(x)
        idx = source_keep(chance, x[:, names.index("src_rownet")] > 0.5, twins.cover(w, curves), tr, tm, o)
        kept = [curves[i] for i in idx]
        parts = window_parts(kept, chance[idx], SCORE_WINDOW)
        q = cut.scorer.chance_paired(np.hstack([x[idx][parts.curve], parts.features])) if idx else np.zeros(0)
        out = cut_curves(kept, parts, q, cut_t, SCORE_WINDOW) if idx else []
        split = [c.by_window(SCORE_WINDOW) for c in kept]
        output = [
            OutputPart(int(k), split[int(i)][int(k)], float(c))
            for i, k, c in zip(parts.curve, parts.window, q, strict=True)
            if c >= cut_t
        ]
        dropped_idx = sorted(set(range(len(curves))) - set(idx))
        dropped = [curves[i] for i in dropped_idx]
        dp = window_parts(dropped, chance[dropped_idx], SCORE_WINDOW)
        ev = evidence_features(dropped, dp, SCORE_WINDOW, probs.probability(w), rows.presence_rows(w, dropped))
        de = density_features(dropped, dp, SCORE_WINDOW, curves, chance, dropped_idx)
        rv = rival_features(dropped, dp, SCORE_WINDOW, output)
        qa = add_scorer.chance_paired(np.hstack([x[dropped_idx][dp.curve], dp.features, ev, de, rv]))
        added = []
        for i in np.unique(dp.curve[qa >= add_t]):
            part = dropped[int(i)].within_windows(
                set(dp.window[(dp.curve == i) & (qa >= add_t)].tolist()), SCORE_WINDOW
            )
            if part is not None:
                added.append(part)
        same = encode_curves(out + added) == produced
        differ += not same
        print(f"{w}: {len(kept)} kept, {len(out)} after the cut, {len(added)} added: {'same' if same else 'DIFFERENT'}")
    print(f"{n} wells, {differ} differ")
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
