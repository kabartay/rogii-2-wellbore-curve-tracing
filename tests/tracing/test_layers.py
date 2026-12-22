import numpy as np

from wct.domain.curves import Curve
from wct.domain.scan import ScanKind
from wct.domain.tracer import Tracer
from wct.tracing.layers import BLACK, LayerConfig, LayerTracer, colour_bins


class Fixed(Tracer):
    def __init__(self, curves):
        self.curves = curves

    def trace(self, prob, image, kind=ScanKind.RGB):
        return list(self.curves)


def _scan():
    """A black solid line at x 100 and a red dashed one at x 103, one stroke wide together, 3,000 rows."""
    image = np.full((3000, 300, 3), 255, np.uint8)
    image[:, 99:102] = (0, 0, 0)
    dashes = (np.arange(3000) // 10) % 2 == 0
    image[dashes, 103:105] = (220, 20, 20)
    return image


def test_colour_bins():
    px = np.array([[255, 255, 255], [0, 0, 0], [220, 20, 20], [20, 20, 220], [128, 128, 128]], np.uint8)
    bins = colour_bins(px, LayerConfig()).tolist()
    assert (bins[0], bins[1], bins[4]) == (-1, BLACK, -1)
    assert bins[2] != bins[3]
    assert min(bins[2], bins[3]) >= 0


def test_layer_added_for_the_second_ink():
    black = Curve.from_json([[100, 0], [100, 2999]])
    curves = LayerTracer(Fixed([black])).trace(np.zeros((3000, 300), np.uint8), _scan())
    assert len(curves) == 2
    layer = np.concatenate(curves[1].pieces)
    assert np.abs(layer[:, 0] - 103.5).max() < 1.5  # on the red ink, not the black
    assert layer[:, 1].max() - layer[:, 1].min() > 2500


def test_no_layer_when_that_ink_is_already_traced():
    black = Curve.from_json([[100, 0], [100, 2999]])
    red = Curve.from_json([[104, 0], [104, 2999]])
    curves = LayerTracer(Fixed([black, red])).trace(np.zeros((3000, 300), np.uint8), _scan())
    assert len(curves) == 2


def test_no_layers_on_palette_scans_when_asked():
    black = Curve.from_json([[100, 0], [100, 2999]])
    prob = np.zeros((3000, 300), np.uint8)
    skip = LayerTracer(Fixed([black]), LayerConfig(skip_palette=True))
    assert len(skip.trace(prob, _scan(), ScanKind.PALETTE)) == 1
    assert len(skip.trace(prob, _scan(), ScanKind.RGB)) == 2
    assert len(LayerTracer(Fixed([black])).trace(prob, _scan(), ScanKind.PALETTE)) == 2


def test_scan_kind_from_pillow_mode():
    assert ScanKind.from_mode("P") is ScanKind.PALETTE
    assert ScanKind.from_mode("1") is ScanKind.BILEVEL
    assert ScanKind.from_mode("CMYK") is ScanKind.OTHER
