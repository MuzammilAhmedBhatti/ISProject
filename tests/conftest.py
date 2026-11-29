import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _natural_like(h, w, channels, seed=0):
    """Smooth gradient + texture + sensor-like noise: behaves like a photo for tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 120 + 60 * np.sin(xx / 23.0) * np.cos(yy / 31.0) + 0.2 * xx
    planes = []
    for c in range(channels):
        noise = rng.normal(0, 3.0, (h, w))
        planes.append(np.clip(base + 10 * c + noise, 0, 255))
    arr = np.stack(planes, -1).astype(np.uint8)
    return arr[..., 0] if channels == 1 else arr


@pytest.fixture
def rgb_cover(tmp_path):
    p = tmp_path / "cover_rgb.png"
    Image.fromarray(_natural_like(128, 160, 3)).save(p)
    return p


@pytest.fixture
def gray_cover(tmp_path):
    p = tmp_path / "cover_gray.png"
    Image.fromarray(_natural_like(128, 128, 1, seed=1)).save(p)
    return p


@pytest.fixture
def rgba_cover(tmp_path):
    arr = _natural_like(64, 64, 3, seed=2)
    alpha = np.full((64, 64), 200, np.uint8)
    p = tmp_path / "cover_rgba.png"
    Image.fromarray(np.dstack([arr, alpha]), "RGBA").save(p)
    return p
