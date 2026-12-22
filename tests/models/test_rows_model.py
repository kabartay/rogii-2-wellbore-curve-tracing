"""RowNet pieces: crop geometry, targets, network shape, matching loss, slot decoding."""

from __future__ import annotations

import copy

import numpy as np
import torch

from wct.domain.curves import Curve
from wct.domain.rows import RowCrop, RowTiling
from wct.models.row_decode import merge_flipped, slot_tracks, tracks_from_probs, unflip
from wct.models.row_infer import predict_tracks
from wct.models.row_loss import crop_loss
from wct.models.row_targets import curve_targets, cut_crop, zone_columns
from wct.models.rownet import RowModelConfig, RowNet, as_input


def test_tiling_rows_line_up_across_crops() -> None:
    tiling = RowTiling(scan_width=2048, scan_height=5000)
    crops = tiling.crops()
    y = tiling.global_rows(len(crops))
    for i, crop in enumerate(crops):
        np.testing.assert_allclose(crop.row_centres(), y[i * tiling.out_step : i * tiling.out_step + crop.out_rows])
    assert crops[-1].top < 5000 <= crops[-1].top + crops[-1].native_rows


def test_targets_and_bins_round_trip_within_a_pixel() -> None:
    crop = RowCrop.for_scan(scan_width=2048, top=100.0)
    curve = Curve.from_pieces([[[300.0, 0.0], [700.0, 2000.0]]])
    t = curve_targets([curve], crop)
    assert t.shape == (1, crop.out_rows)
    y = crop.row_centres()
    np.testing.assert_allclose(crop.to_native(t[0].astype(np.float64)), 300.0 + 0.2 * y, atol=1.0)


def test_cut_crop_scales_and_pads_white() -> None:
    image = np.zeros((300, 2048, 3), dtype=np.uint8)
    out = cut_crop(image, RowCrop.for_scan(2048, top=200.0, rows=64, width=128))
    assert out.shape == (64, 128, 3)
    assert out[0].max() == 0
    assert out[-1].min() == 255


def test_zone_columns_marks_rectangles() -> None:
    crop = RowCrop.for_scan(scan_width=16, top=0.0, rows=8, width=16)  # scale 1: cell centres at 1, 3, 5, ...
    z = zone_columns(np.array([[0.0, 0.0, 7.0, 3.0]]), crop)
    assert z.shape == (4, 8)
    assert z[:2, :4].all()
    assert not z[:, 4:].any()
    assert not z[2:].any()


def test_rownet_output_shape() -> None:
    net = RowNet(channels=(4, 8, 8, 8, 8), slots=5, dim=32, pixel_dim=8, layers=1)
    out = net(torch.rand(2, 3, 64, 128))
    assert out.shape == (2, 5, 32, 65)


def test_unmatched_slot_is_free_outside_the_zone() -> None:
    logits = torch.full((1, 2, 4), -20.0)
    zone = np.array([[True, True, False], [True, True, False]])
    out_of_zone = logits.clone()
    out_of_zone[..., 2] = 20.0  # all mass on the column outside the zone
    absent = logits.clone()
    absent[..., 3] = 20.0
    empty = np.zeros((0, 2), dtype=np.float32)
    a, _ = crop_loss(out_of_zone, empty, zone)
    b, _ = crop_loss(absent, empty, zone)
    assert abs(float(a) - float(b)) < 1e-4


def test_matching_loss_learns_one_crop() -> None:
    torch.manual_seed(0)
    logits = torch.zeros(3, 6, 9, requires_grad=True)
    targets = np.array([[1.0, 1.5, 2.0, np.nan, np.nan, np.nan], [6.0, 6.0, 6.0, 6.0, 6.0, 6.0]], dtype=np.float32)
    zone = np.ones((6, 8), dtype=bool)
    opt = torch.optim.Adam([logits], lr=0.5)
    first = None
    for _ in range(60):
        loss, matched = crop_loss(logits, targets, zone)
        first = float(loss.detach()) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert matched == 2
    assert float(loss) < 0.2 * first
    x, presence = slot_tracks(logits.detach())
    found = sorted(np.round(x[presence > 0.5]).astype(int).tolist())
    assert found.count(6) == 6
    assert 1 in found
    assert 2 in found


def test_flipped_pass_in_another_slot_order_averages_back_to_the_plain_pass() -> None:
    torch.manual_seed(0)
    plain = torch.randn(3, 6, 11)
    plain[0, :, 2] += 8.0
    plain[1, :, 7] += 8.0
    plain[2, :, -1] += 8.0
    mirrored = torch.cat([plain[..., :-1].flip(-1), plain[..., -1:]], dim=-1)[[2, 0, 1]]
    torch.testing.assert_close(unflip(unflip(mirrored)), mirrored)
    merged = merge_flipped(plain, unflip(mirrored))
    torch.testing.assert_close(merged, torch.softmax(plain, dim=-1))
    bins, presence = tracks_from_probs(merged)
    np.testing.assert_allclose(bins[:2, 0], [2.0, 7.0], atol=0.1)
    assert presence[2].max() < 0.05


def test_predict_tracks_with_flip_on_a_tiny_network() -> None:
    net = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1).build().eval()
    image = np.full((300, 200, 3), 255, np.uint8)
    tiling, tracks = predict_tracks(net, image, "cpu", keep_presence=0.0, flip=True)
    assert len(tracks) == len(tiling.crops())
    assert tracks[0][0].shape == tracks[0][1].shape


def test_input_is_contiguous_channels_first() -> None:
    crops = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3)
    x = as_input(crops[:, :, ::-1], "cpu")
    assert x.shape == (2, 3, 4, 6)
    assert x.is_contiguous()
    assert x.dtype == torch.float32
    torch.testing.assert_close(x[1, 2, 3, 0], torch.tensor(float(crops[1, 3, 5, 2]) / 255))


def _tiny_training_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (4, 32, 64, 3), dtype=np.uint8)
    targets = np.full((4, 2, 16), np.nan, np.float32)
    targets[:, 0] = 10.0
    zones = np.ones((4, 16, 32), bool)
    return images, targets, zones


def test_training_resumed_after_an_epoch_matches_an_uninterrupted_run() -> None:
    from wct.models.row_train import RowTrainConfig, train_rows

    tiny = RowModelConfig(channels=(4, 8), slots=2, dim=8, pixel_dim=8, layers=1)
    cfg = RowTrainConfig(epochs=3, batch=2)
    images, targets, zones = _tiny_training_data()
    torch.manual_seed(1)
    straight = tiny.build()
    start = {k: v.clone() for k, v in straight.state_dict().items()}
    history = train_rows(straight, images, targets, zones, cfg, "cpu", log=lambda _: None)

    saved: dict[int, tuple[dict, dict]] = {}

    def keep(epoch: int, state: dict) -> None:
        # A deep copy, as the kernel's torch.save is: the optimiser state holds live tensors.
        saved[epoch] = ({k: v.clone() for k, v in interrupted.state_dict().items()}, copy.deepcopy(state))

    interrupted = tiny.build()
    interrupted.load_state_dict(start)
    train_rows(interrupted, images, targets, zones, RowTrainConfig(epochs=3, batch=2), "cpu", lambda _: None, keep)
    weights, state = saved[1]
    resumed = tiny.build()
    resumed.load_state_dict(weights)
    again = train_rows(resumed, images, targets, zones, cfg, "cpu", log=lambda _: None, resume=state)
    assert again == history
    for key, value in straight.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value)
