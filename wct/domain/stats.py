"""Paired comparison of two runs over the same wells."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from wct.domain.errors import ConfigurationError


@dataclass(frozen=True)
class PairedComparison:
    """Mean scores of runs A and B over common wells and the bootstrap interval of ``A - B``.

    Higher scores are better, so A beats B when the interval lies above zero.
    """

    n: int
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    wins: int
    losses: int

    @property
    def a_better(self) -> bool:
        """True when the 95% interval of ``A - B`` lies above zero."""
        return self.ci_low > 0.0


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    resamples: int = 2000,
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
) -> PairedComparison:
    """Bootstrap over wells of the (optionally weighted) mean score difference ``A - B``.

    Args:
        a: Score per well of run A.
        b: Score per well of run B.
        resamples: Bootstrap resamples.
        seed: Seed of the resampling.
        weights: Weight per well (``kind_weights``); wells without one weigh 0. ``None`` weighs all equally.

    Returns:
        The comparison over the wells both runs scored.

    Raises:
        ConfigurationError: If the runs share no scored well.
    """
    common = sorted(set(a) & set(b))
    if not common:
        raise ConfigurationError("the two runs share no scored well")
    va = np.array([a[w] for w in common])
    vb = np.array([b[w] for w in common])
    wt = np.ones(len(common)) if weights is None else np.array([weights.get(w, 0.0) for w in common])
    if wt.sum() <= 0:
        raise ConfigurationError("the weights give no common well a positive weight")
    d = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(resamples, len(d)))
    means = (d[idx] * wt[idx]).sum(axis=1) / np.maximum(wt[idx].sum(axis=1), 1e-12)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return PairedComparison(
        n=len(common),
        mean_a=float(np.average(va, weights=wt)),
        mean_b=float(np.average(vb, weights=wt)),
        delta=float(np.average(d, weights=wt)),
        ci_low=float(lo),
        ci_high=float(hi),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def kind_weights(kinds: Mapping[str, Hashable], target: Iterable[Hashable]) -> dict[str, float]:
    """Importance weights that give a validation set the target set's mix of kinds (DESIGN D19).

    A well of kind ``k`` weighs ``share of k in target / share of k in kinds``, so a weighted mean over the
    validation wells estimates the mean over a set with the target's mix. Kinds absent from the validation set
    cannot be represented; the other kinds' target shares are renormalised without them.

    Args:
        kinds: Kind of every validation well (for example its scan's storage kind).
        target: The kind of every well of the target set (for example the test wells).

    Returns:
        Weight per validation well, averaging 1 over the validation wells.

    Raises:
        ConfigurationError: If no kind of the target occurs in the validation set.
    """
    val = Counter(kinds.values())
    tgt = Counter(k for k in target if k in val)
    if not tgt:
        raise ConfigurationError("no kind of the target set occurs in the validation set")
    n_val, n_tgt = sum(val.values()), sum(tgt.values())
    return {w: (tgt[k] / n_tgt) / (val[k] / n_val) for w, k in kinds.items()}
