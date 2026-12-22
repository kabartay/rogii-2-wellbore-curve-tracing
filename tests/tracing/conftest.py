import numpy as np
import pytest


def draw_vertical(mask, image, x, y0, y1, colour, width=3):
    mask[y0:y1, x - width // 2 : x + width // 2 + 1] = True
    image[y0:y1, x - width // 2 : x + width // 2 + 1] = colour


@pytest.fixture
def two_lines():
    """Two vertical curves of different colours; the left one has a 120-row gap."""
    h, w = 3000, 300
    mask = np.zeros((h, w), bool)
    image = np.full((h, w, 3), 255, np.uint8)
    draw_vertical(mask, image, 60, 100, 1200, (200, 0, 0))
    draw_vertical(mask, image, 61, 1320, 2800, (200, 0, 0))
    draw_vertical(mask, image, 220, 50, 2900, (0, 0, 200))
    return mask, image
