"""Diagnose the pipeline's wrong keeps on a union run (IDEAS K1, OpenSpec ``wrong-keeps``).

A wrong keep is a curve the pipeline keeps (out-of-fold chance, twin suppression at ``t`` / ``o``;
``oracle_select.pipeline_selection``) that the metric pairs in no 1,600-row window. Among the kept curves the script
prints the wrong-keep count and share by source (RowNet or mask), scan kind, chance, length, the largest twin cover
with another kept curve and the scored windows the curve enters; the kept-curve features that still separate wrong
from right keeps (AUC); and, from the stored ``<run>__or_fixkeep`` and ``<run>__or_pipe`` scores, how the gain of
removing them is spread over wells and scan kinds.

Usage: .venv/bin/python scripts/analysis/wrong_keeps.py <union run> <probability folder> <t> <o> [procs]
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from oracle_select import pipeline_selection
from sklearn.metrics import roc_auc_score

from wct.adapters.images import TiffImages
from wct.adapters.layout import DataLayout
from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]


def breakdown(title: str, groups: np.ndarray, wrong: np.ndarray, unpaired: np.ndarray, order: Sequence[str]) -> None:
    """Prints kept count, wrong keeps, their share and their unpaired windows per group.

    Args:
        title: Heading.
        groups: Group label per kept curve.
        wrong: Wrong-keep flag per kept curve.
        unpaired: Unpaired windows per kept curve.
        order: Group labels in print order.
    """
    print(f"{title}:")
    for g in order:
        on = groups == g
        if not on.any():
            continue
        n, k = int(on.sum()), int((on & wrong).sum())
        print(
            f"  {g:>14s}  kept {n:5d}  wrong {k:5d} ({k / n:5.1%})  "
            f"unpaired windows of wrong {unpaired[on & wrong].sum():6.0f}"
        )


def bins(values: np.ndarray, edges: Sequence[float], fmt: str = "{:.2f}") -> tuple[np.ndarray, list[str]]:
    """Labels of ``values`` in the half-open bins between ``edges``, and the labels in order."""
    labels = [f"[{fmt.format(a)}, {fmt.format(b)})" for a, b in itertools.pairwise(edges)]
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(labels) - 1)
    return np.array(labels)[idx], labels


def main() -> None:
    """Prints the wrong-keep breakdowns of the run at ``t`` / ``o``."""
    run, folder, t, o = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    sel = pipeline_selection(run, folder, t, o, procs)
    images = TiffImages(DataLayout(REPO / "data/raw"))
    col = {n: i for i, n in enumerate(sel.names)}
    rows, max_cover, kinds = [], [], []
    for w in sel.ids:
        on = np.flatnonzero(sel.wells == w)
        kept = np.flatnonzero(sel.kept[w])
        cov = sel.cover[w]
        scan_kind = str(images.kind(w))
        for i in kept:
            others = kept[kept != i]
            both = np.maximum(cov[i, others], cov[others, i]) if len(others) else np.zeros(1)
            rows.append(on[i])
            max_cover.append(float(both.max()))
            kinds.append(scan_kind)
    r = np.array(rows)
    x, y, p = sel.x[r], sel.y[r], sel.chance[r]
    cover, kind = np.array(max_cover), np.array(kinds)
    wrong = y[:, 0] == 0
    unpaired = y[:, 1]
    print(
        f"{run} at t {t} o {o}: kept {len(r)}, wrong keeps {int(wrong.sum())} ({wrong.mean():.1%}); "
        f"of these, in no scored window {int((wrong & (y.sum(axis=1) == 0)).sum())}"
    )
    source = np.where(x[:, col["src_rownet"]] > 0.5, "rownet", "mask")
    breakdown("source", source, wrong, unpaired, ["rownet", "mask"])
    kinds_order = sorted(set(kind.tolist()))
    breakdown("scan kind", kind, wrong, unpaired, kinds_order)
    g, labels = bins(p, [t, 0.3, 0.4, 0.5, 0.7, 0.9, 1.01])
    breakdown("chance", g, wrong, unpaired, labels)
    length = x[:, col["length"]]
    q = np.quantile(length, [0, 0.25, 0.5, 0.75, 1.0])
    g, labels = bins(length, [*q[:-1], q[-1] + 1], "{:.0f}")
    breakdown("length quartile (px)", g, wrong, unpaired, labels)
    g, labels = bins(cover, [0.0, 0.01, 0.1, 0.3, o, 1.01])
    breakdown("largest twin cover with another kept curve", g, wrong, unpaired, labels)
    scored = y.sum(axis=1)
    g, labels = bins(scored, [0, 1, 2, 3, 5, 1e9], "{:.0f}")
    breakdown("scored windows entered", g, wrong, unpaired, labels)
    print("kept-curve features that separate wrong from right keeps (AUC, 0.5 = none):")
    aucs = []
    for n, j in col.items():
        v = x[:, j]
        ok = np.isfinite(v)
        if ok.sum() < 100 or len(set(wrong[ok].tolist())) < 2 or np.ptp(v[ok]) == 0:
            continue
        aucs.append((roc_auc_score(wrong[ok], v[ok]), n, float(ok.mean())))
    aucs.append((roc_auc_score(wrong, p), "chance (OOF)", 1.0))
    aucs.append((roc_auc_score(wrong, cover), "largest twin cover", 1.0))
    for a, n, share in sorted(aucs, key=lambda e: -abs(e[0] - 0.5))[:14]:
        print(f"  {n:>22s}  AUC {a:.3f}  (defined on {share:.0%})")
    store = JsonRunStore(REPO / "runs")
    fix, pipe = store.scores(f"{run}__or_fixkeep"), store.scores(f"{run}__or_pipe")
    if fix and pipe:
        common = [w for w in sel.ids if fix.get(w) is not None and pipe.get(w) is not None]
        gain = np.array([fix[w] - pipe[w] for w in common])  # type: ignore[operator]
        per_well = {w: int(((sel.y[sel.wells == w, 0] == 0) & sel.kept[w]).sum()) for w in common}
        top = np.sort(gain)[::-1]
        total = gain.sum()
        print(
            f"gain of removing the wrong keeps: mean {gain.mean():+.4f} over {len(common)} wells; "
            f"wells gaining {int((gain > 1e-9).sum())}, losing {int((gain < -1e-9).sum())}; "
            f"top 10% of wells hold {top[: len(top) // 10].sum() / total:.0%}, "
            f"top 25% {top[: len(top) // 4].sum() / total:.0%}"
        )
        counts = np.array([per_well[w] for w in common])
        print(f"  correlation of a well's gain with its wrong keeps: {np.corrcoef(gain, counts)[0, 1]:.2f}")
        well_kind = np.array([str(images.kind(w)) for w in common])
        test_kinds = [str(images.kind(w)) for w in DataLayout(REPO / "data/raw").test_ids()]
        for k in kinds_order:
            on = well_kind == k
            if on.any():
                print(
                    f"  {k:>14s}  wells {int(on.sum()):3d}  test share {test_kinds.count(k) / len(test_kinds):5.1%}  "
                    f"mean gain {gain[on].mean():+.4f}  wrong keeps per well {counts[on].mean():.1f}"
                )


if __name__ == "__main__":
    main()
