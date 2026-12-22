"""Several RowNets as one: averaged weights and averaged distributions."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from wct.domain.errors import ConfigurationError
from wct.models.row_blend import RowBlend, average_weights, blend_nets
from wct.models.row_decode import merge_probs
from wct.models.rownet import RowModelConfig


def _net(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return RowModelConfig(channels=(4, 8), slots=3, dim=8, pixel_dim=8, layers=1).build().eval()


def _slots() -> torch.Tensor:
    """Two present slots at bins 2 and 7 and one absent, as probabilities ``(3, 5, 11)``."""
    logits = torch.zeros(3, 5, 11)
    logits[0, :, 2] += 8.0
    logits[1, :, 7] += 8.0
    logits[2, :, -1] += 8.0
    return torch.softmax(logits, dim=-1)


def test_average_weights_is_the_mean_of_each_parameter() -> None:
    a, b = _net(0).state_dict(), _net(1).state_dict()
    mean = average_weights([a, b])
    assert mean.keys() == a.keys()
    for key, value in mean.items():
        if value.is_floating_point():
            torch.testing.assert_close(value, (a[key] + b[key]) / 2)
    _net(2).load_state_dict(mean)


def test_average_weights_refuses_other_architectures_and_nothing() -> None:
    other = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1).build()
    with pytest.raises(ConfigurationError, match="not of one architecture"):
        average_weights([_net(0).state_dict(), other.state_dict()])
    with pytest.raises(ConfigurationError, match="no RowNet weights"):
        average_weights([])


def test_merge_probs_of_reordered_passes_is_the_pass_itself() -> None:
    p = _slots()
    torch.testing.assert_close(merge_probs([p, p[[2, 0, 1]], p[[1, 2, 0]]]), p)
    with pytest.raises(ConfigurationError, match="no RowNet passes"):
        merge_probs([])


def test_blend_of_one_network_twice_gives_its_distribution() -> None:
    net = _net(0)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        alone = torch.softmax(net(x), dim=-1)
        blended = torch.softmax(RowBlend([net, net])(x), dim=-1)
    torch.testing.assert_close(blended, alone, atol=1e-5, rtol=1e-4)


def test_blend_needs_a_network() -> None:
    with pytest.raises(ConfigurationError, match="no RowNets"):
        RowBlend([])


def test_blend_nets_picks_the_way() -> None:
    a, b = _net(0), _net(1)
    assert blend_nets([a], "weights") is a
    assert isinstance(blend_nets([a, b], "distributions"), RowBlend)
    mean = average_weights([a.state_dict(), b.state_dict()])
    torch.testing.assert_close(dict(blend_nets([a, b], "weights").state_dict()), mean)
    with pytest.raises(ConfigurationError, match="unknown RowNet blend"):
        blend_nets([a, b], "votes")
