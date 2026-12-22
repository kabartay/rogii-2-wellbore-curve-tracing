"""RowNet on a pretrained trunk and training on rounds of fresh crops."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wct.domain.errors import ConfigurationError
from wct.models.row_infer import predict_tracks
from wct.models.row_loss import batched_losses, crop_loss
from wct.models.row_stream import RowStreamConfig, augment, rate, train_stream
from wct.models.rownet import RowModelConfig

TINY = RowModelConfig(channels=(4, 4, 8, 8), slots=3, dim=8, pixel_dim=8, layers=2, encoder="resnet10t")


def _crops(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """White crops of 64 x 64 with one or two straight vertical strokes (some crops have none)."""
    rng = np.random.default_rng(seed)
    images = np.full((n, 64, 64, 3), 255, np.uint8)
    targets = np.full((n, 3, 32), np.nan, np.float32)
    for i in range(n):
        for k in range(i % 3):
            b = int(rng.integers(2, 30))
            images[i, :, 2 * b : 2 * b + 2] = 0
            targets[i, k] = b
    zones = np.ones((n, 32, 32), bool)
    zones[:, :, :1] = False
    return images, targets, zones


def test_batched_losses_equal_the_loss_of_each_crop() -> None:
    torch.manual_seed(0)
    _, targets, zones = _crops(6)
    targets[4, 0, 5:20] = np.nan
    logits = torch.randn(6, 3, 32, 33)
    together = batched_losses(logits, torch.from_numpy(targets), torch.from_numpy(zones))
    for i in range(6):
        alone, _ = crop_loss(logits[i], targets[i][np.isfinite(targets[i]).any(axis=1)], zones[i])
        torch.testing.assert_close(together[i], alone)
    none = np.full_like(targets, np.nan)
    assert batched_losses(logits, torch.from_numpy(none), torch.from_numpy(zones)).shape == (6,)


def test_encoder_network_has_rownets_output_and_scores_any_layer() -> None:
    net = TINY.build().eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        layers = net.layer_logits(x, {0, 1})
        assert (len(layers), net.depth) == (2, 2)
        assert layers[-1].shape == (2, 3, 32, 33)
        torch.testing.assert_close(net(x), layers[-1])
    tiling, tracks = predict_tracks(net, np.full((300, 200, 3), 255, np.uint8), "cpu", keep_presence=0.0, flip=True)
    assert len(tracks) == len(tiling.crops())


def test_encoder_network_refuses_widths_that_do_not_fit() -> None:
    with pytest.raises(ConfigurationError, match="does not fit"):
        RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, encoder="resnet10t").build()


def test_mirrored_crops_keep_their_targets_on_the_stroke() -> None:
    torch.manual_seed(1)
    images, targets, zones = _crops(12)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    x, t, z = augment(x, torch.from_numpy(targets), torch.from_numpy(zones))
    mirrored = 0
    for i in range(12):
        mirrored += int(not z[i, 0, -1])
        for curve in t[i][torch.isfinite(t[i]).any(dim=1)]:
            assert x[i, :, 0, 2 * int(curve[0])].max() < x[i].max() - 0.3
    assert 0 < mirrored < 12


def test_rate_rises_then_falls_to_the_final_share() -> None:
    assert rate(0.0, 0.1, 0.01) == pytest.approx(1e-3)
    assert rate(0.1, 0.1, 0.01) == pytest.approx(1.0)
    assert rate(1.0, 0.1, 0.01) == pytest.approx(0.01)
    assert rate(1.3, 0.1, 0.01) == pytest.approx(0.01)


def test_stream_training_lowers_the_held_out_loss_and_stops_at_the_limit() -> None:
    cfg = RowStreamConfig(rounds=8, batch=8, lr=3e-3, encoder_lr=3e-3, ema=0.5, eval_every=2)
    saved: list[int] = []
    torch.manual_seed(0)
    ema, report = train_stream(
        TINY.build(), (_crops(48, k) for k in range(8)), cfg, 48, 0, "cpu", _crops(12, 99), lambda _: None,
        lambda net: saved.append(1),
    )  # fmt: skip
    held = [loss for _, loss in report["held_out"]]
    assert not ema.training
    assert (report["steps"], len(report["loss"]), len(held), len(saved)) == (48, 8, 4, 4)
    assert held[-1] < 0.8 * held[0]
    short = RowStreamConfig(rounds=8, batch=8, max_hours=1e-9)
    _, report = train_stream(TINY.build(), (_crops(16, k) for k in range(8)), short, 16, 0, "cpu", log=lambda _: None)
    assert report["steps"] == 2


def test_stream_training_stops_and_keeps_its_weights_when_memory_runs_low() -> None:
    cfg = RowStreamConfig(rounds=3, batch=8)
    saved: list[int] = []
    _, report = train_stream(
        TINY.build(), (_crops(16, k) for k in range(3)), cfg, 6, 0, "cpu", log=lambda _: None,
        on_eval=lambda net: saved.append(1), free_gb=lambda: 1.0,
    )  # fmt: skip
    assert report["steps"] == 1
    assert len(saved) == 1
