"""RowNet logits -> slot tracks: each slot's column (in bins) and presence on every output row of a crop.

With horizontal-flip test-time augmentation, the slots of the flipped pass are matched one-to-one to those of the
plain pass (slots have no fixed identity), and matched slots' distributions are averaged before decoding.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from wct.domain.errors import ConfigurationError
from wct.domain.types import Float32Array


def slot_tracks(logits: torch.Tensor, window: int = 2) -> tuple[Float32Array, Float32Array]:
    """Column and presence of every slot on every row of one crop.

    Args:
        logits: ``(K, R, C + 1)`` RowNet output for one crop (last entry: absent).
        window: Half-width of the bin window around the most likely bin.

    Returns:
        ``(K, R)`` float32 columns in bins and ``(K, R)`` float32 presence (1 - P(absent)).
    """
    return tracks_from_probs(torch.softmax(logits.float(), dim=-1), window)


def tracks_from_probs(p: torch.Tensor, window: int = 2) -> tuple[Float32Array, Float32Array]:
    """``slot_tracks`` from probabilities instead of logits.

    The column is the probability-weighted mean of the bins within ``window`` of the most likely bin, which gives
    sub-bin positions without being pulled by a second curve elsewhere in the row.

    Args:
        p: ``(K, R, C + 1)`` per-row distributions over the columns and absent.
        window: Half-width of the bin window around the most likely bin.

    Returns:
        ``(K, R)`` float32 columns in bins and ``(K, R)`` float32 presence (1 - P(absent)).
    """
    cols = p[..., :-1]
    n_cols = cols.shape[-1]
    best = cols.argmax(dim=-1, keepdim=True)
    offsets = torch.arange(-window, window + 1, device=p.device)
    idx = (best + offsets).clamp(0, n_cols - 1)
    w = cols.gather(-1, idx)
    x = (w * idx.float()).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-12)
    presence = 1.0 - p[..., -1]
    return x.cpu().numpy().astype(np.float32), presence.cpu().numpy().astype(np.float32)


def unflip(logits: torch.Tensor) -> torch.Tensor:
    """Logits of a horizontally flipped crop in the plain crop's columns (bin b <-> bin C - 1 - b; absent kept)."""
    return torch.cat([logits[..., :-1].flip(-1), logits[..., -1:]], dim=-1)


def _match_slots(p: torch.Tensor, q: torch.Tensor, scale: float) -> torch.Tensor:
    """For every slot of ``p``, the index of the slot of ``q`` paired with it (see ``merge_probs``)."""
    xp, pp = (torch.from_numpy(a) for a in tracks_from_probs(p))
    xq, pq = (torch.from_numpy(a) for a in tracks_from_probs(q))
    both = torch.minimum(pp[:, None], pq[None])
    far = ((xp[:, None] - xq[None]).abs() / scale).clamp(max=1.0)
    cost = ((pp[:, None] - pq[None]).abs() + both * far).mean(dim=-1)
    rows, cols = linear_sum_assignment(cost.numpy())
    return torch.as_tensor(cols[np.argsort(rows)], device=q.device)


def merge_probs(passes: Sequence[torch.Tensor], scale: float = 8.0) -> torch.Tensor:
    """Average of several passes' distributions over one crop, slot by matched slot.

    The first pass fixes the slot order; every further pass is matched one-to-one to the mean of those before it. The
    cost of pairing slot i with slot j is, averaged over rows, the presence difference plus, where both are present,
    their column distance in units of ``scale`` bins (capped at 1).

    Args:
        passes: Per pass, ``(K, R, C + 1)`` probabilities in the same columns.
        scale: Column distance, in bins, that costs as much as a full presence mismatch.

    Returns:
        ``(K, R, C + 1)`` averaged probabilities in the first pass's slot order.

    Raises:
        ConfigurationError: If ``passes`` is empty.
    """
    if not passes:
        raise ConfigurationError("no RowNet passes to merge")
    total = passes[0]
    for n, q in enumerate(passes[1:], start=1):
        total = total + q[_match_slots(total / n, q, scale)]
    return total / len(passes)


def merge_flipped(plain: torch.Tensor, flipped: torch.Tensor, scale: float = 8.0) -> torch.Tensor:
    """Average of one crop's plain and flipped passes (``merge_probs``).

    Args:
        plain: ``(K, R, C + 1)`` logits of the crop.
        flipped: ``(K, R, C + 1)`` logits of the flipped crop, already in the plain columns (``unflip``).
        scale: See ``merge_probs``.

    Returns:
        ``(K, R, C + 1)`` averaged probabilities in the plain slot order.
    """
    return merge_probs([torch.softmax(plain.float(), dim=-1), torch.softmax(flipped.float(), dim=-1)], scale)
