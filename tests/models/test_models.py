import numpy as np
import torch

from wct.models.crops import IGNORE, CropConfig, sample_crops, zone_mask
from wct.models.infer import predict_probability
from wct.models.loss import curve_loss
from wct.models.unet import UNet


def test_unet_shape_and_size():
    net = UNet()
    assert sum(p.numel() for p in net.parameters()) == 1_558_337  # the host baseline's 1.56 M
    out = UNet((4, 8)).eval()(torch.zeros(2, 3, 37, 53))
    assert out.shape == (2, 1, 37, 53)


def test_zone_mask_is_inclusive_and_clipped():
    m = zone_mask(np.array([[1.0, 2.0, 3.0, 4.0], [-5.0, 8.0, 100.0, 100.0]]), 10, 6)
    assert m[2:5, 1:4].all()
    assert not m[1, 1]
    assert not m[5, 1]
    assert m[8:, :].all()


def test_crops_label_outside_zone_as_ignore():
    rng = np.random.default_rng(0)
    image = np.full((600, 300, 3), 255, np.uint8)
    mask = np.zeros((600, 300), bool)
    mask[:, 100] = True
    zone = np.zeros((600, 300), bool)
    zone[:, :150] = True
    images, labels = sample_crops(image, mask, zone, rng, CropConfig(size=64, per_well=8, positive=4, margin=8))
    assert images.shape == (8, 64, 64, 3)
    assert labels.shape == (8, 64, 64)
    assert set(np.unique(labels)) <= {0, 1, IGNORE}
    assert (labels == 1).any()


def test_loss_ignores_unlabelled_pixels():
    labels = torch.full((1, 8, 8), IGNORE, dtype=torch.uint8)
    labels[0, :, :4] = 0
    logits = torch.zeros(1, 1, 8, 8)
    base = curve_loss(logits, labels)
    logits[0, 0, :, 4:] = 50.0  # confident curve, but only where labels are ignored
    assert torch.isclose(curve_loss(logits, labels), base)


def test_tiled_prediction_covers_the_image():
    net = UNet((4, 8)).eval()
    prob = predict_probability(net, np.zeros((130, 70, 3), np.uint8), "cpu", tile=32, overlap=8, batch=3)
    assert prob.shape == (130, 70)
    assert prob.dtype == np.uint8
