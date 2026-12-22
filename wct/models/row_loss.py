"""Training loss of RowNet: slots matched to annotated curves, row-wise cross-entropy.

For every crop, each annotated curve is matched to one slot (Hungarian assignment on the per-row cross-entropy
cost). A matched slot learns the curve's column on its present rows, as a two-bin soft target (the bins either side
of the sub-bin position, weighted by distance), and "absent" on the other rows. Unmatched slots learn "absent".
Probability on columns outside the evaluation zone counts as "absent": curves there are real but not annotated, so a
slot that follows one there is not penalised.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from wct.domain.types import BoolArray, Float32Array


def _soft_indices(targets: torch.Tensor, n_cols: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bin indices ``(lo, hi)`` and the weight of ``hi`` for present rows; absent rows point both at ``n_cols``."""
    present = torch.isfinite(targets)
    t = torch.where(present, targets, torch.zeros_like(targets)).clamp(0, n_cols - 1)
    lo = t.floor().long().clamp(max=n_cols - 1)
    hi = (lo + 1).clamp(max=n_cols - 1)
    w = t - lo.float()
    lo = torch.where(present, lo, torch.full_like(lo, n_cols))
    hi = torch.where(present, hi, torch.full_like(hi, n_cols))
    return lo, hi, torch.where(present, w, torch.zeros_like(w))


def crop_loss(logits: torch.Tensor, targets: Float32Array, zone: BoolArray) -> tuple[torch.Tensor, int]:
    """Loss of one crop.

    Args:
        logits: ``(K, R, C + 1)`` RowNet output for the crop (last entry of a row: absent).
        targets: ``(G, R)`` annotated curves' columns in bins, NaN where absent (``curve_targets``).
        zone: ``(R, C)`` bool, True inside the evaluation zone (``zone_columns``).

    Returns:
        The loss (mean over matched slots plus mean over unmatched slots) and the number of matched slots.
    """
    k, r, c1 = logits.shape
    n_cols = c1 - 1
    logp = torch.log_softmax(logits.float(), dim=-1)
    zone_t = torch.from_numpy(zone).to(logits.device)
    # "Absent" = P(absent) + P(columns outside the zone): curves there are real but not annotated.
    free = torch.cat([~zone_t, torch.ones(r, 1, dtype=torch.bool, device=logits.device)], dim=1)
    absent_free = -torch.logsumexp(logp.masked_fill(~free[None], float("-inf")), dim=-1)  # (K, R)
    unmatched = absent_free.mean(dim=1)  # (K,)
    g = len(targets)
    if g == 0:
        return unmatched.mean(), 0
    tg = torch.from_numpy(np.asarray(targets[:k], dtype=np.float32)).to(logits.device)
    g = len(tg)
    lo, hi, w = _soft_indices(tg, n_cols)  # (G, R)
    present = torch.isfinite(tg)
    lp_lo = logp.gather(2, lo.t()[None].expand(k, r, g)).transpose(1, 2)  # (K, G, R)
    lp_hi = logp.gather(2, hi.t()[None].expand(k, r, g)).transpose(1, 2)  # (K, G, R)
    present_ce = -((1 - w)[None] * lp_lo + w[None] * lp_hi)
    row_ce = torch.where(present[None], present_ce, absent_free[:, None, :])
    matched_ce = row_ce.mean(dim=2)  # (K, G)
    cost = (matched_ce - unmatched[:, None]).detach().cpu().numpy()
    slot_idx, curve_idx = linear_sum_assignment(cost)
    chosen = torch.zeros(k, dtype=torch.bool, device=logits.device)
    chosen[torch.from_numpy(slot_idx).to(logits.device)] = True
    matched = matched_ce[torch.from_numpy(slot_idx).to(logits.device), torch.from_numpy(curve_idx).to(logits.device)]
    loss = matched.mean()
    if (~chosen).any():
        loss = loss + unmatched[~chosen].mean()
    return loss, len(slot_idx)


def batch_loss(logits: torch.Tensor, targets: list[Float32Array], zones: list[BoolArray]) -> torch.Tensor:
    """Mean ``crop_loss`` over a batch: ``logits`` ``(N, K, R, C + 1)``, one target array and zone per crop."""
    losses = [crop_loss(logits[i], targets[i], zones[i])[0] for i in range(len(targets))]
    return torch.stack(losses).mean()


def batched_losses(logits: torch.Tensor, targets: torch.Tensor, zones: torch.Tensor) -> torch.Tensor:
    """``crop_loss`` of every crop of a batch, computed together (one transfer to the CPU for all matchings).

    Args:
        logits: ``(N, K, R, C + 1)`` RowNet output.
        targets: ``(N, G, R)`` annotated curves' columns in bins, NaN where absent; a curve of NaN only is padding,
            and padding comes after the curves.
        zones: ``(N, R, C)`` bool, True inside the evaluation zone.

    Returns:
        ``(N,)`` losses.
    """
    n, k, r, c1 = logits.shape
    logp = torch.log_softmax(logits.float(), dim=-1)
    inside = torch.cat([zones, torch.zeros(n, r, 1, dtype=torch.bool, device=zones.device)], dim=2)
    absent_free = -torch.logsumexp(logp.masked_fill(inside[:, None], float("-inf")), dim=-1)  # (N, K, R)
    unmatched = absent_free.mean(dim=2)  # (N, K)
    counts = torch.isfinite(targets).any(dim=2).sum(dim=1).clamp(max=k).tolist()
    g = max(counts)
    if g == 0:
        return unmatched.mean(dim=1)
    tg = targets[:, :g]
    lo, hi, w = _soft_indices(tg, c1 - 1)  # (N, G, R)
    shape = (n, k, r, g)
    lp_lo = logp.gather(3, lo.transpose(1, 2)[:, None].expand(shape)).transpose(2, 3)  # (N, K, G, R)
    lp_hi = logp.gather(3, hi.transpose(1, 2)[:, None].expand(shape)).transpose(2, 3)
    present_ce = -((1 - w)[:, None] * lp_lo + w[:, None] * lp_hi)
    row_ce = torch.where(torch.isfinite(tg)[:, None], present_ce, absent_free[:, :, None, :])
    matched_ce = row_ce.mean(dim=3)  # (N, K, G)
    cost = (matched_ce - unmatched[:, :, None]).detach().cpu().numpy()
    losses = []
    for i, count in enumerate(counts):
        if count == 0:
            losses.append(unmatched[i].mean())
            continue
        slots, curves = linear_sum_assignment(cost[i, :, :count])
        slot_idx = torch.as_tensor(slots, device=logits.device)
        loss = matched_ce[i, slot_idx, torch.as_tensor(curves, device=logits.device)].mean()
        if count < k:
            rest = torch.ones(k, dtype=torch.bool, device=logits.device)
            rest[slot_idx] = False
            loss = loss + unmatched[i][rest].mean()
        losses.append(loss)
    return torch.stack(losses)
