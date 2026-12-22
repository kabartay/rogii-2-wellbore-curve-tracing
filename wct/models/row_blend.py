"""Several trained RowNets as one: their weights averaged, or their per-row distributions averaged slot by slot.

Averaging weights (a model soup) needs networks from one training lineage (one fine-tuned from the other); averaging
distributions works for any networks over the same crops and costs one forward pass per network. Both return a module
with RowNet's interface, so inference and flip test-time augmentation (``wct.models.row_infer``) run unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from wct.domain.errors import ConfigurationError
from wct.models.row_decode import merge_probs


def average_weights(states: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The mean of several networks' parameters and batch-norm statistics.

    Args:
        states: ``state_dict`` of each network; all of one architecture.

    Returns:
        A ``state_dict`` of the same keys; integer buffers (batch-norm step counts) are the first network's.

    Raises:
        ConfigurationError: If ``states`` is empty or the networks' keys or shapes differ.
    """
    if not states:
        raise ConfigurationError("no RowNet weights to average")
    first = states[0]
    for n, other in enumerate(states[1:], start=2):
        if first.keys() != other.keys() or any(first[k].shape != other[k].shape for k in first):
            raise ConfigurationError(f"RowNet weights 1 and {n} are not of one architecture")
    return {
        k: torch.stack([s[k] for s in states]).mean(dim=0) if v.is_floating_point() else v.clone()
        for k, v in first.items()
    }


class RowBlend(nn.Module):
    """Mean per-row distribution of several RowNets, slots matched to the first network's.

    Args:
        nets: The networks, all with the same output shape.

    Raises:
        ConfigurationError: If ``nets`` is empty.
    """

    def __init__(self, nets: Sequence[nn.Module]) -> None:
        super().__init__()
        if not nets:
            raise ConfigurationError("no RowNets to blend")
        self.nets = nn.ModuleList(nets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, K, R, C + 1)`` log-probabilities; a softmax over the last axis gives the mean distribution back."""
        passes = [torch.softmax(net(x).float(), dim=-1) for net in self.nets]
        merged = [merge_probs([p[i] for p in passes]) for i in range(len(x))]
        return torch.stack(merged).clamp(min=1e-12).log()


def blend_nets(nets: Sequence[nn.Module], how: str) -> nn.Module:
    """One network from several.

    Args:
        nets: Networks of one architecture; the first is changed in place when their weights are averaged.
        how: ``weights`` (``average_weights``) or ``distributions`` (``RowBlend``); ignored for a single network.

    Returns:
        The network itself if it is alone, else the blend.

    Raises:
        ConfigurationError: If ``nets`` is empty or ``how`` is unknown.
    """
    if how not in ("weights", "distributions"):
        raise ConfigurationError(f"unknown RowNet blend {how!r}")
    if len(nets) == 1:
        return nets[0]
    if how == "distributions":
        return RowBlend(nets)
    mean = average_weights([net.state_dict() for net in nets])
    nets[0].load_state_dict(mean)
    return nets[0]
