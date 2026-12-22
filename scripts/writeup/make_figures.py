"""Figures for the Kaggle writeup (docs/WRITEUP.md) from scores recorded in docs/DESIGN.md; no competition data.

Run with matplotlib, which the project environment does not carry:

    uv run --with matplotlib python scripts/writeup/make_figures.py

Writes ``docs/figures/card.png`` (2:1 card whose middle square is the thumbnail), ``progress.png`` and
``scan_types.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "figures"

# Reference categorical slots 1-3 (validated for lines and bars on white), text inks and grid.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

# (decision, b12, public, private): DESIGN section 5 and the README results table.
STEPS: list[tuple[str, float, float, float]] = [
    ("D10", 0.6058, 0.5800, 0.6097),
    ("D11", 0.6509, 0.6263, 0.6580),
    ("D20", 0.7038, 0.6646, 0.6957),
    ("D23", 0.7613, 0.6999, 0.7143),
    ("D24", 0.7847, 0.7341, 0.7568),
    ("D33", 0.7960, 0.7487, 0.7644),
    ("D34", 0.8044, 0.7585, 0.7736),
    ("D38", 0.8134, 0.7780, 0.7939),
    ("D48", 0.8140, 0.7782, 0.7961),
    ("D52", 0.8511, 0.8505, 0.8484),
    ("D53", 0.8606, 0.8547, 0.8599),
    ("D54", 0.8591, 0.8523, 0.8642),
]

# Curve-PQ on batch 12 by scan type (FINDINGS F8).
SCAN_TYPES = ["RGB", "RGBA", "Palette", "Bilevel"]
BY_TYPE: dict[str, list[float]] = {
    "D48": [0.8270, 0.8804, 0.7082, 0.6979],
    "D52": [0.8553, 0.9055, 0.7861, 0.8067],
    "D53": [0.8638, 0.9065, 0.8047, 0.8276],
}


def _style(ax: plt.Axes) -> None:
    """Recessive axes: no top or right spine, light horizontal grid, secondary-ink ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def card() -> None:
    """1120 x 560 px card (2:1); Kaggle crops the square thumbnail from its middle.

    The score and the line fill the middle square; the side panels carry only text that the cover can spare.
    """
    fig = plt.figure(figsize=(5.6, 2.8), dpi=200)
    fig.text(0.5, 0.86, "0.8642", fontsize=30, fontweight="bold", color=INK, ha="center", va="center")
    fig.text(0.5, 0.72, "private Curve-PQ", fontsize=9, color=INK_2, ha="center", va="center")
    ax = fig.add_axes((0.315, 0.12, 0.395, 0.52))
    private = [s[3] for s in STEPS]
    ax.plot(range(len(STEPS)), private, color=BLUE, linewidth=2.2, marker="o", markersize=4.5, markeredgecolor="white")
    ax.set_xticks([0, len(STEPS) - 1], [STEPS[0][0], STEPS[-1][0]], fontsize=7)
    ax.set_yticks([0.6, 0.7, 0.8], ["0.6", "0.7", "0.8"])
    ax.set_ylim(0.58, 0.88)
    _style(ax)
    ax.tick_params(labelsize=7)
    for i, line in enumerate(("Scanned", "well logs", "to traced", "curves")):
        fig.text(0.04, 0.62 - i * 0.08, line, fontsize=12, color=INK, va="center")
    fig.text(
        0.96,
        0.5,
        "12 submitted\nsteps\n\nD10  0.610\nD54  0.864",
        fontsize=9.5,
        color=INK_2,
        ha="right",
        va="center",
        linespacing=1.4,
    )
    fig.savefig(OUT / "card.png", facecolor="white")
    plt.close(fig)


def progress() -> None:
    """Batch 12, public and private Curve-PQ for every submitted step."""
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    x = list(range(len(STEPS)))
    series = [("batch 12", 1, BLUE), ("public", 2, ORANGE), ("private", 3, AQUA)]
    for name, col, colour in series:
        ys = [s[col] for s in STEPS]
        ax.plot(x, ys, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=name)
    ends = {"batch 12": 0.8591, "public": 0.8523, "private": 0.8642}
    offsets = {"batch 12": 0, "public": -12, "private": 12}
    for name, _, _ in series:
        ax.annotate(
            name, (x[-1], ends[name]), xytext=(10, offsets[name]), textcoords="offset points", va="center", color=INK
        )
    ax.set_xticks(x, [s[0] for s in STEPS])
    ax.set_xlim(-0.4, len(STEPS) + 0.6)
    ax.set_ylabel("Curve-PQ", color=INK_2)
    ax.set_xlabel("decision (docs/DESIGN.md), in order", color=INK_2)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Every submitted step: batch 12 (415 held-out wells), public and private", color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "progress.png", facecolor="white")
    plt.close(fig)


def scan_types() -> None:
    """Batch 12 Curve-PQ by scan type for D48, D52 and D53."""
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    width = 0.26
    for i, (run, colour) in enumerate(zip(BY_TYPE, (BLUE, ORANGE, AQUA), strict=True)):
        xs = [j + (i - 1) * width for j in range(len(SCAN_TYPES))]
        bars = ax.bar(xs, BY_TYPE[run], width=width, color=colour, edgecolor="white", linewidth=2, label=run)
        if run == "D53":
            ax.bar_label(bars, fmt="%.3f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(
        range(len(SCAN_TYPES)),
        [f"{t}\n{s} of test" for t, s in zip(SCAN_TYPES, ("57%", "5%", "18%", "19%"), strict=True)],
    )
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("Curve-PQ on batch 12", color=INK_2)
    ax.legend(frameon=False, ncols=3, loc="upper right", fontsize=9)
    ax.set_title("Palette and bilevel scans gained most from D52's network", color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "scan_types.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    """Writes the three figures."""
    OUT.mkdir(parents=True, exist_ok=True)
    card()
    progress()
    scan_types()


if __name__ == "__main__":
    main()
