"""Reads ``kind_reweight.json``: weighted training and per-kind thresholds against the pipeline as it is.

Thresholds are chosen by 5-fold cross-validation over wells (chosen on four folds, applied to the fifth), so every
reported score is out of sample for its threshold. ``flat`` wells are palette and bilevel scans.

Usage: .venv/bin/python scripts/analysis/kind_reweight_report.py <union run>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wct.domain.stats import paired_bootstrap

REPO = Path(__file__).resolve().parents[2]
FLAT = ("palette", "bilevel")


def chosen(
    table: dict[str, dict[str, float]], wells: list[str], groups: dict[str, int], weights: dict[str, float] | None
) -> dict[str, float]:
    """Per well, its score at the threshold that is best on the other folds' wells of its group."""
    order = np.random.default_rng(0).permutation(len(wells))
    fold = {wells[int(i)]: k % 5 for k, i in enumerate(order)}
    out = {}
    for k in range(5):
        for g in set(groups.values()):
            train = [w for w in wells if fold[w] != k and groups[w] == g]
            wt = [1.0 if weights is None else weights[w] for w in train]
            best = max(table, key=lambda t: float(np.average([table[t][w] for w in train], weights=wt)))
            out.update({w: table[best][w] for w in wells if fold[w] == k and groups[w] == g})
    return out


def main() -> None:
    """Prints each variant's b12 and test-mix score and its paired difference to the plain pipeline."""
    data = json.loads((REPO / "runs" / sys.argv[1] / "kind_reweight.json").read_text())
    kinds, weights, scores = data["kinds"], data["weights"], data["scores"]
    wells = sorted(w for w in kinds if all(s[w] is not None for s in scores.values()))
    one = dict.fromkeys(wells, 0)
    two = {w: int(kinds[w] in FLAT) for w in wells}
    for stage in ("cut", "add"):
        tables = {m: {k: v for k, v in scores.items() if k.startswith(f"{stage}_{m}_")} for m in ("plain", "weighted")}
        for m, table in tables.items():
            print(stage, m, {k[-3:]: round(float(np.mean([v[w] for w in wells])), 4) for k, v in table.items()})
        base = chosen(tables["plain"], wells, one, None)
        variants = {
            "threshold chosen on the test mix": chosen(tables["plain"], wells, one, weights),
            "threshold per group (flat / colour)": chosen(tables["plain"], wells, two, None),
            "weighted training": chosen(tables["weighted"], wells, one, None),
            "weighted training, threshold per group": chosen(tables["weighted"], wells, two, None),
        }
        print(f"{stage}: plain {np.mean(list(base.values())):.4f}")
        for name, got in variants.items():
            c = paired_bootstrap(got, base)
            t = paired_bootstrap(got, base, weights=weights)
            flat = float(np.mean([got[w] - base[w] for w in wells if two[w]]))
            print(
                f"  {name}: {c.delta:+.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}]; test mix {t.delta:+.4f} "
                f"[{t.ci_low:+.4f}, {t.ci_high:+.4f}]; flat wells {flat:+.4f}"
            )


if __name__ == "__main__":
    main()
