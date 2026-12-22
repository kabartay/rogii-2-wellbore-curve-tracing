"""Does batch 12 look like the test set? Adversarial validation on well-level features of our own runs.

For every well of b12 and of test, features come from the probability map's size and from stored runs of two
tracers on the same maps (a base and a variant, usually without and with colour layers): curve counts, lengths,
and the number of curves the variant adds. Quantiles per set are printed, then a gradient-boosted classifier tries
to tell the sets apart (5-fold ROC AUC; 0.5 means indistinguishable) and reports which features it uses.

Nothing per well is written; the output is aggregate.

Usage: .venv/bin/python scripts/analysis/test_shift.py <base tracer> <variant tracer> <maps name, e.g. wct-full>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from wct.adapters.results import JsonRunStore
from wct.domain.curves import parse_curves

REPO = Path(__file__).resolve().parents[2]
Image.MAX_IMAGE_PIXELS = None  # our own maps; only the header is read
NAMES = (
    "height",
    "width",
    "base_curves",
    "base_total_len",
    "base_median_len",
    "variant_curves",
    "added_curves",
    "added_share",
)


def features(base: str, variant: str, maps: str, well_set: str) -> np.ndarray:
    """Feature rows of every well traced in both runs of one set."""
    store = JsonRunStore(REPO / "runs")
    b = store.traced(f"{base}__{maps}-prob_{well_set}__{well_set}")
    v = store.traced(f"{variant}__{maps}-prob_{well_set}__{well_set}")
    folder = REPO / "runs/kernels" / maps / f"prob_{well_set}"
    rows = []
    for w in sorted(set(b) & set(v)):
        with Image.open(folder / f"{w}.png") as im:
            width, height = im.size
        bc = parse_curves(b[w].curves, w)
        vc = parse_curves(v[w].curves, w)
        lengths = np.array([c.length for c in bc]) if bc else np.zeros(1)
        added = len(vc) - len(bc)
        rows.append(
            [height, width, len(bc), lengths.sum(), np.median(lengths), len(vc), added, added / max(len(vc), 1)]
        )
    return np.array(rows, dtype=np.float64)


def main() -> None:
    """Prints quantiles per set, the adversarial AUC and permutation importances."""
    base, variant, maps = sys.argv[1], sys.argv[2], sys.argv[3]
    x12, xt = features(base, variant, maps, "b12"), features(base, variant, maps, "test")
    print(f"b12 {len(x12)} wells, test {len(xt)} wells")
    print(f"{'feature':16s} {'b12 q25 / q50 / q75':>30s} {'test q25 / q50 / q75':>30s}")
    for j, n in enumerate(NAMES):
        a = np.percentile(x12[:, j], [25, 50, 75])
        t = np.percentile(xt[:, j], [25, 50, 75])
        print(f"{n:16s} {' / '.join(f'{q:8.1f}' for q in a):>30s} {' / '.join(f'{q:8.1f}' for q in t):>30s}")
    x = np.vstack([x12, xt])
    y = np.concatenate([np.zeros(len(x12)), np.ones(len(xt))])
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    print(f"adversarial ROC AUC (5-fold): {roc_auc_score(y, p):.3f}")
    imp = permutation_importance(model.fit(x, y), x, y, scoring="roc_auc", n_repeats=5, random_state=0)
    for j in np.argsort(-imp.importances_mean):
        print(f"  {NAMES[j]:16s} {imp.importances_mean[j]:+.3f}")
    test_like = p[: len(x12)]
    print(f"b12 wells by P(test): q50 {np.median(test_like):.2f}, share above 0.5 {np.mean(test_like > 0.5):.2f}")


if __name__ == "__main__":
    main()
