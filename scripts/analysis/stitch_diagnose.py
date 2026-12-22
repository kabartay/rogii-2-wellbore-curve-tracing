"""Why RowNet tracks that reach a crop boundary are not joined (OpenSpec ``row-stitch``, IDEAS R3).

For every pair of consecutive crops, a track "reaches" the boundary when it is present (at the decoding presence)
on at least ``min_shared`` of the shared rows. Each reaching track without a join is classified by its best
counterpart across the boundary: none with enough shared present rows, best median distance within ``max_dx`` (lost
to the one-to-one assignment), or the distance band it falls in. Prints totals over the wells.

Usage: .venv/bin/python scripts/analysis/stitch_diagnose.py <tracks folder> [presence] [max_dx]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from wct.adapters.row_tracks import load_tracks
from wct.tracing.row_stitch import StitchConfig, _links

BANDS = (6.0, 10.0, 16.0, 25.0, 50.0)


def _band(d: float, max_dx: float) -> str:
    if d <= max_dx:
        return f"<= {max_dx:g} (lost to assignment)"
    for b in BANDS:
        if d <= b:
            return f"<= {b:g}"
    return f"> {BANDS[-1]:g}"


def main() -> None:
    """Prints reaching, joined and unjoined track ends with the reason for each unjoined one."""
    folder = Path(sys.argv[1])
    cfg = StitchConfig(
        presence=float(sys.argv[2]) if len(sys.argv) > 2 else 0.5,
        max_dx=float(sys.argv[3]) if len(sys.argv) > 3 else 6.0,
    )
    counts: Counter[str] = Counter()
    for path in sorted(folder.glob("*.npz")):
        tiling, tracks = load_tracks(path)
        ov = tiling.out_overlap
        xs = []
        for crop, (bins, presence) in zip(tiling.crops(), tracks, strict=False):
            x = np.where(presence >= cfg.presence, crop.to_native(bins.astype(np.float64)), np.nan)
            xs.append(x[np.isfinite(x).sum(axis=1) >= cfg.min_rows])
        for i in range(len(xs) - 1):
            a, b = xs[i], xs[i + 1]
            links = _links(a, b, ov, cfg)
            joined_a = {p for p, _ in links}
            joined_b = {q for _, q in links}
            xa, xb = a[:, -ov:], b[:, :ov]
            for side, ends, other, joined in (("upper", xa, xb, joined_a), ("lower", xb, xa, joined_b)):
                for k in range(len(ends)):
                    if np.isfinite(ends[k]).sum() < cfg.min_shared:
                        continue
                    counts[f"{side} reaching"] += 1
                    if k in joined:
                        counts[f"{side} joined"] += 1
                        continue
                    both = np.isfinite(ends[k])[None] & np.isfinite(other)
                    shared = both.sum(axis=1)
                    ok = shared >= cfg.min_shared
                    if not ok.any():
                        counts[f"{side} unjoined: no counterpart with {cfg.min_shared}+ shared rows"] += 1
                        continue
                    diff = np.where(both, np.abs(ends[k][None] - other), np.nan)
                    with np.errstate(all="ignore"):
                        med = np.nanmedian(diff[ok], axis=1)
                    counts[f"{side} unjoined: best {_band(float(np.nanmin(med)), cfg.max_dx)}"] += 1
    for key in sorted(counts):
        print(f"{counts[key]:>8}  {key}")


if __name__ == "__main__":
    main()
