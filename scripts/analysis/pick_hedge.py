"""What a second final pick adds to the first (IDEAS S1).

Kaggle scores each final pick on the private split (700 of the 1,000 test wells) and keeps the better one. With
per-well b12 scores standing in for test wells, every trial draws 700 wells with replacement and takes the mean of
each pick over the same wells; the paired draw keeps the per-well correlation of the two pipelines. Reported per
candidate: its b12 mean, its per-well correlation with the first pick, the share of trials it beats the first pick
and the expected gain of the better-of-two over the first pick alone. Only well sampling is modelled, not a shift
between b12 and the test wells.

Usage: .venv/bin/python scripts/analysis/pick_hedge.py <first pick run> <candidate run> [<candidate run> ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from wct.adapters.results import JsonRunStore

REPO = Path(__file__).resolve().parents[2]
PRIVATE_WELLS = 700
TRIALS = 20000


def main() -> None:
    """Prints the hedge value of every candidate against the first pick."""
    first, candidates = sys.argv[1], sys.argv[2:]
    store = JsonRunStore(REPO / "runs")
    a_scores = {w: s for w, s in store.scores(first).items() if s is not None}
    ids = sorted(a_scores)
    a = np.array([a_scores[w] for w in ids])
    draws = np.random.default_rng(0).integers(0, len(ids), size=(TRIALS, PRIVATE_WELLS))
    ma = a[draws].mean(axis=1)
    print(f"{first}: b12 {a.mean():.4f} over {len(ids)} wells; {TRIALS} draws of {PRIVATE_WELLS} wells")
    for run in candidates:
        scores = store.scores(run)
        b = np.array([scores[w] if scores.get(w) is not None else 0.0 for w in ids])
        mb = b[draws].mean(axis=1)
        gain = float(np.mean(np.maximum(ma, mb)) - ma.mean())
        print(
            f"  {run}: b12 {b.mean():.4f}  well corr {np.corrcoef(a, b)[0, 1]:.3f}  "
            f"P(beats first) {np.mean(mb > ma):.3f}  better-of-two gain {gain:+.5f}"
        )


if __name__ == "__main__":
    main()
