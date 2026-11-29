"""Image loading/saving helpers shared by StegoKit and StegoScan.

Only *lossless* formats are supported as stego output (PNG, BMP, TIFF, PGM):
a lossy re-encode (JPEG, WebP) would destroy the LSB plane and the payload.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

LOSSLESS_EXT = {".png", ".bmp", ".tif", ".tiff", ".pgm", ".ppm"}
IMAGE_EXT = LOSSLESS_EXT | {".jpg", ".jpeg", ".webp", ".gif"}


@dataclass
class Carrier:
    """Pixel data split into the part we embed in and the part we preserve."""

    pixels: np.ndarray            # uint8, shape (H, W) or (H, W, C) - embeddable channels
    alpha: np.ndarray | None      # uint8 (H, W) alpha channel kept untouched
    mode: str                     # PIL mode of `pixels` ("L" or "RGB")

    @property
    def n_samples(self) -> int:
        return int(self.pixels.size)

    def to_image(self) -> Image.Image:
        img = Image.fromarray(self.pixels, self.mode)
        if self.alpha is not None:
            img = img.convert("RGBA")
            img.putalpha(Image.fromarray(self.alpha, "L"))
        return img


def load_carrier(path: str | Path) -> Carrier:
    img = Image.open(path)
    img.load()
    alpha = None
    if img.mode in ("L", "RGB"):
        mode = img.mode
    elif img.mode == "RGBA":
        alpha = np.array(img.getchannel("A"), dtype=np.uint8)
        img, mode = img.convert("RGB"), "RGB"
    elif img.mode in ("1", "I;16", "I", "F"):
        img, mode = img.convert("L"), "L"
    else:  # P, LA, CMYK, YCbCr ...
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = img.convert("RGBA")
            alpha = np.array(rgba.getchannel("A"), dtype=np.uint8)
        img, mode = img.convert("RGB"), "RGB"
    return Carrier(np.array(img, dtype=np.uint8), alpha, mode)


def check_output_path(path: str | Path) -> Path:
    """Raise ValueError unless ``path`` has a lossless image extension."""
    path = Path(path)
    if path.suffix.lower() not in LOSSLESS_EXT:
        raise ValueError(
            f"refusing to save stego image as '{path.suffix}': use a lossless "
            f"format ({', '.join(sorted(LOSSLESS_EXT))}) or the payload is destroyed"
        )
    return path


def save_carrier(carrier: Carrier, path: str | Path) -> None:
    carrier.to_image().save(check_output_path(path))


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a 2-D uint8 array (luminance) for steganalysis."""
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def load_planes(path: str | Path) -> list[np.ndarray]:
    """Load an image as a list of 2-D uint8 colour planes (1 for gray, 3 for RGB).

    Steganalysis must run on the *raw* channels, not on a luminance mix -
    converting RGB to gray averages the LSBs away.
    """
    c = load_carrier(path)
    if c.pixels.ndim == 2:
        return [c.pixels]
    return [c.pixels[..., i] for i in range(c.pixels.shape[2])]


def iter_images(folder: str | Path, recursive: bool = True):
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    for p in sorted(folder.glob(pattern)):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            yield p
