"""Features of a well's kept curves per 1,600-row depth window (IDEAS K2b, OpenSpec ``window-selection``).

The metric scores every window on its own, so a selection can keep a curve in some windows and cut it out of others
(``Curve.within_windows``). A per-window classifier needs, for every (curve, window) the curve reaches: the part's
extent, its share of the curve and its place along it, and how crowded the window is with the other kept curves. The
curve's own features and chance are joined to these by the caller.

IDEAS K2c adds context (``evidence_features``, ``density_features``, ``stack_features``): the networks' evidence
along the part, the candidates that competed for the window before selection, and a first-stage classifier's chances
of the same curve's other parts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from wct.domain.curves import Curve
from wct.domain.types import ByteArray, FloatArray
from wct.tracing.curve_features import curve_samples

WINDOW_FEATURE_NAMES: tuple[str, ...] = (
    "win_rows",
    "win_cover",
    "win_len_share",
    "win_position",
    "win_edge",
    "win_n_windows",
    "win_x_std",
    "win_n_kept",
    "win_chance_rank",
    "win_chance_sum",
    "win_chance_max_other",
    "win_nearest_dx",
    "win_chance",
)


@dataclass(frozen=True)
class WindowParts:
    """Every (curve, window) part of a well's kept curves, with its features.

    Attributes:
        curve: Curve index per part.
        window: Window index per part (rows ``[k * window, (k + 1) * window]``).
        features: ``(parts, len(WINDOW_FEATURE_NAMES))`` features.
    """

    curve: np.ndarray
    window: np.ndarray
    features: FloatArray


def _rows_and_x(part: Curve) -> tuple[float, float, float]:
    """Rows covered, mean x and x spread of a curve part (points weighted equally)."""
    rows = sum(float(np.ptp(p[:, 1])) for p in part.pieces)
    xs = np.concatenate([p[:, 0] for p in part.pieces])
    return rows, float(xs.mean()), float(xs.std())


def window_parts(curves: list[Curve], chances: FloatArray, window: float) -> WindowParts:
    """The parts of ``curves`` in every depth window they reach, with ``WINDOW_FEATURE_NAMES`` features.

    Args:
        curves: A well's kept curves.
        chances: Chance of being paired per curve (the curve classifier's).
        window: Window height in rows.

    Returns:
        The parts in curve order, then window order.
    """
    curve_idx: list[int] = []
    window_idx: list[int] = []
    raw: list[tuple[float, float, float, float, float, int]] = []  # rows, length, x mean, x std, position, n
    for i, c in enumerate(curves):
        top, bottom = c.y_span
        first, last = math.floor(top / window), math.floor(bottom / window)
        windows = list(range(first, last + 1))
        total = max(c.length, 1e-9)
        parts = c.by_window(window)
        for j, k in enumerate(windows):
            part = parts.get(k)
            if part is None:
                continue
            rows, x_mean, x_std = _rows_and_x(part)
            curve_idx.append(i)
            window_idx.append(k)
            position = j / (len(windows) - 1) if len(windows) > 1 else 0.5
            raw.append((rows, part.length / total, x_mean, x_std, position, len(windows)))
    n = len(raw)
    feats = np.zeros((n, len(WINDOW_FEATURE_NAMES)))
    if n == 0:
        return WindowParts(np.zeros(0, np.int64), np.zeros(0, np.int64), feats)
    ci, wi = np.array(curve_idx), np.array(window_idx)
    r = np.array(raw)
    chance = chances[ci]
    feats[:, 0] = r[:, 0]
    feats[:, 1] = r[:, 0] / window
    feats[:, 2] = r[:, 1]
    feats[:, 3] = r[:, 4]
    feats[:, 4] = (r[:, 4] == 0) | (r[:, 4] == 1)
    feats[:, 5] = r[:, 5]
    feats[:, 6] = r[:, 3]
    for k in np.unique(wi):
        on = np.flatnonzero(wi == k)
        c = chance[on]
        feats[on, 7] = len(on)
        feats[on, 8] = (np.argsort(np.argsort(-c, kind="stable"), kind="stable") + 1) / len(on)
        feats[on, 9] = c.sum()
        for a, row in enumerate(on):
            others = np.delete(on, a)
            feats[row, 10] = chance[others].max() if len(others) else 0.0
            feats[row, 11] = np.abs(r[others, 2] - r[row, 2]).min() if len(others) else window
    feats[:, 12] = chance
    return WindowParts(ci, wi, feats)


def cut_curves(
    curves: list[Curve], parts: WindowParts, chance: FloatArray, threshold: float, window: float
) -> list[Curve]:
    """Every curve cut down to its windows whose part chance reaches ``threshold``; curves left empty are dropped.

    Args:
        curves: The curves ``parts`` was built from.
        parts: Their window parts (``window_parts``).
        chance: Chance of being paired per part.
        threshold: Smallest kept part chance.
        window: Window height in rows.

    Returns:
        The cut curves, in order.
    """
    out: list[Curve] = []
    for i, c in enumerate(curves):
        windows = parts.window[(parts.curve == i) & (chance >= threshold)]
        part = c.within_windows(set(windows.tolist()), window)
        if part is not None:
            out.append(part)
    return out


# IDEAS K2c (OpenSpec ``window-context``): context a part's own features do not carry.

EVIDENCE_FEATURE_NAMES: tuple[str, ...] = (
    "win_prob_mean",
    "win_prob_p10",
    "win_row_presence",
    "win_row_p10",
    "win_row_fill",
)
DENSITY_FEATURE_NAMES: tuple[str, ...] = (
    "win_cand_n",
    "win_cand_chance_sum",
    "win_cand_near_n",
    "win_cand_near_max",
)
STACK_FEATURE_NAMES: tuple[str, ...] = (
    "win_prev_chance",
    "win_next_chance",
    "win_curve_min",
    "win_curve_mean",
    "win_curve_max",
    "win_curve_parts",
)
NEAR_PX = 16.0  # candidates whose part's mean x is this close to the part's count as near (twins, rivals)


def evidence_features(
    curves: list[Curve],
    parts: WindowParts,
    window: float,
    prob: ByteArray,
    rows: Sequence[tuple[FloatArray, FloatArray] | None],
) -> FloatArray:
    """What the networks say along every part: ``EVIDENCE_FEATURE_NAMES``.

    Args:
        curves: The curves ``parts`` was built from.
        parts: Their window parts (``window_parts``).
        window: Window height in rows.
        prob: ``(H, W)`` uint8 probability map of the mask network.
        rows: Per curve, the native rows and presence of its present RowNet output rows (``RowCurve.row_y``,
            ``RowCurve.row_presence``); None for a curve RowNet did not decode (a mask curve).

    Returns:
        ``(len(parts.curve), len(EVIDENCE_FEATURE_NAMES))``: mean and 10th-percentile probability (0..255) along the
        part; mean and 10th-percentile RowNet presence over the curve's present rows inside the window, and their
        share of the part's rows (NaN for mask curves or no present row in the window).
    """
    out = np.full((len(parts.curve), len(EVIDENCE_FEATURE_NAMES)), np.nan)
    height, width = prob.shape
    by_curve: dict[int, dict[int, Curve]] = {}
    for n, (i, k) in enumerate(zip(parts.curve.tolist(), parts.window.tolist(), strict=True)):
        if i not in by_curve:
            by_curve[i] = curves[i].by_window(window)
        part = by_curve[i][k]
        p = curve_samples(part)
        xs = np.clip(np.rint(p[:, 0]).astype(np.int64), 0, width - 1)
        ys = np.clip(np.rint(p[:, 1]).astype(np.int64), 0, height - 1)
        pr = prob[ys, xs].astype(np.float64)
        out[n, 0] = pr.mean()
        out[n, 1] = np.percentile(pr, 10)
        presence = rows[i]
        if presence is None or len(presence[0]) < 2:
            continue
        ry, rp = presence
        top, bottom = part.y_span
        on = (ry >= top) & (ry <= bottom)
        if not on.any():
            continue
        step = float(np.median(np.diff(ry)))
        out[n, 2] = rp[on].mean()
        out[n, 3] = np.percentile(rp[on], 10)
        out[n, 4] = min(1.0, on.sum() * step / max(bottom - top, step))
    return out


def density_features(
    curves: list[Curve],
    parts: WindowParts,
    window: float,
    candidates: list[Curve],
    candidate_chances: FloatArray,
    kept_index: Sequence[int],
) -> FloatArray:
    """How many candidates competed for every part's window before selection: ``DENSITY_FEATURE_NAMES``.

    Args:
        curves: The kept curves ``parts`` was built from.
        parts: Their window parts (``window_parts``).
        window: Window height in rows.
        candidates: Every candidate curve of the well, kept or not.
        candidate_chances: The curve classifier's chance per candidate.
        kept_index: Index into ``candidates`` of every kept curve, in ``curves`` order.

    Returns:
        ``(len(parts.curve), len(DENSITY_FEATURE_NAMES))``: candidates with a part in the window and their summed
        chance; other candidates whose part's mean x lies within ``NEAR_PX`` of the part's, and their best chance
        (0 if none).

    Raises:
        ValueError: If ``kept_index`` does not give one candidate per kept curve.
    """
    if len(kept_index) != len(curves):
        raise ValueError(f"{len(kept_index)} kept indices for {len(curves)} kept curves")
    out = np.zeros((len(parts.curve), len(DENSITY_FEATURE_NAMES)))
    if len(parts.curve) == 0:
        return out
    cand_window: list[int] = []
    cand_idx: list[int] = []
    cand_x: list[float] = []
    for j, c in enumerate(candidates):
        for k, part in c.by_window(window).items():
            cand_window.append(k)
            cand_idx.append(j)
            cand_x.append(_rows_and_x(part)[1])
    cw, cj, cx = np.array(cand_window), np.array(cand_idx), np.array(cand_x)
    chance = np.asarray(candidate_chances, dtype=np.float64)
    own_x = {(j, k): x for j, k, x in zip(cj.tolist(), cw.tolist(), cx.tolist(), strict=True)}
    for n, (i, k) in enumerate(zip(parts.curve.tolist(), parts.window.tolist(), strict=True)):
        on = cw == k
        out[n, 0] = on.sum()
        out[n, 1] = chance[cj[on]].sum()
        me = int(kept_index[i])
        x = own_x.get((me, k))
        if x is None:
            continue
        near = on & (cj != me) & (np.abs(cx - x) <= NEAR_PX)
        out[n, 2] = near.sum()
        out[n, 3] = chance[cj[near]].max() if near.any() else 0.0
    return out


def stack_features(parts: WindowParts, chance: FloatArray) -> FloatArray:
    """The same curve's other parts as seen by a first-stage part classifier: ``STACK_FEATURE_NAMES``.

    Args:
        parts: A well's window parts (``window_parts``).
        chance: The first-stage chance of being paired per part.

    Returns:
        ``(len(parts.curve), len(STACK_FEATURE_NAMES))``: the chance of the curve's part in the previous and next
        window (NaN where the curve has none), the curve's smallest, mean and largest part chance and its number of
        parts.
    """
    out = np.full((len(parts.curve), len(STACK_FEATURE_NAMES)), np.nan)
    at = {(i, k): n for n, (i, k) in enumerate(zip(parts.curve.tolist(), parts.window.tolist(), strict=True))}
    for i in np.unique(parts.curve):
        on = np.flatnonzero(parts.curve == i)
        c = chance[on]
        out[on, 2] = c.min()
        out[on, 3] = c.mean()
        out[on, 4] = c.max()
        out[on, 5] = len(on)
        for n in on:
            k = int(parts.window[n])
            prev, nxt = at.get((int(i), k - 1)), at.get((int(i), k + 1))
            out[n, 0] = chance[prev] if prev is not None else np.nan
            out[n, 1] = chance[nxt] if nxt is not None else np.nan
    return out


# IDEAS K3 (OpenSpec ``window-add``): a dropped candidate's part against what the selection already outputs.

RIVAL_FEATURE_NAMES: tuple[str, ...] = (
    "rival_n",
    "rival_chance_sum",
    "rival_near_dx",
    "rival_near_chance",
    "rival_cover",
)
RIVAL_PX = 8.0  # a candidate point this close to an output part's point is covered by it


@dataclass(frozen=True)
class OutputPart:
    """A part of the selection's output in one depth window.

    Attributes:
        window: Window index.
        part: The curve's part in that window.
        chance: The part classifier's chance of it being paired.
    """

    window: int
    part: Curve
    chance: float


def rival_features(curves: list[Curve], parts: WindowParts, window: float, output: Sequence[OutputPart]) -> FloatArray:
    """Every candidate part against the output parts in its window: ``RIVAL_FEATURE_NAMES``.

    Args:
        curves: The candidates ``parts`` was built from.
        parts: Their window parts (``window_parts``).
        window: Window height in rows.
        output: The selection's output parts of the same well.

    Returns:
        ``(len(parts.curve), len(RIVAL_FEATURE_NAMES))``: output parts in the window and their summed chance; the x
        distance between the part's and the nearest output part's mean x (``window`` if none) and that part's chance
        (0 if none); the share of the part's sample points within ``RIVAL_PX`` of an output part.
    """
    out = np.zeros((len(parts.curve), len(RIVAL_FEATURE_NAMES)))
    by_window: dict[int, list[tuple[float, float, FloatArray]]] = {}
    for o in output:
        pts = curve_samples(o.part)
        by_window.setdefault(o.window, []).append((float(pts[:, 0].mean()), o.chance, pts))
    trees = {k: cKDTree(np.concatenate([p for _, _, p in v])) for k, v in by_window.items()}
    split: dict[int, dict[int, Curve]] = {}
    for n, (i, k) in enumerate(zip(parts.curve.tolist(), parts.window.tolist(), strict=True)):
        rivals = by_window.get(k, [])
        out[n, 2] = window
        if not rivals:
            continue
        if i not in split:
            split[i] = curves[i].by_window(window)
        pts = curve_samples(split[i][k])
        x = float(pts[:, 0].mean())
        dx = np.array([abs(rx - x) for rx, _, _ in rivals])
        near = int(dx.argmin())
        out[n, 0] = len(rivals)
        out[n, 1] = sum(c for _, c, _ in rivals)
        out[n, 2] = dx[near]
        out[n, 3] = rivals[near][1]
        d, _ = trees[k].query(pts, distance_upper_bound=RIVAL_PX + 1e-9)
        out[n, 4] = float(np.isfinite(d).mean())
    return out
