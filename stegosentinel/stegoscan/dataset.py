"""Labelled dataset generation for training/evaluating StegoScan.

Stego images are produced with the *real* StegoKit embedding functions. We
embed uniformly random bits instead of running AES for every training image:
AES-GCM ciphertext is computationally indistinguishable from random bits, so
the pixels are statistically identical - just ~100x faster to generate.

Every (cover, method, rate) combination uses its own deterministic RNG seed,
so the dataset is exactly reproducible.
"""

from __future__ import annotations

import zlib

import numpy as np

from ..stegokit.methods import embed_bits

METHODS = ("seq", "random", "lsbm")
RATES = (0.05, 0.1, 0.2, 0.4)          # bits per pixel


def variant_seed(cover_id: int, method: str, rate: float, base_seed: int = 2026) -> int:
    return zlib.crc32(f"{base_seed}:{cover_id}:{method}:{rate}".encode())


def make_stego(cover: np.ndarray, method: str, rate: float, seed: int) -> np.ndarray:
    """Embed ``rate`` bits-per-sample of random bits into ``cover`` (any shape)."""
    rng = np.random.default_rng(seed)
    flat = cover.reshape(-1)
    n_bits = int(round(rate * flat.size))
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    # A fresh random order per image = a different secret key per image.
    order = np.arange(flat.size) if method == "seq" else rng.permutation(flat.size)
    return embed_bits(flat, bits, order, method, rng=rng).reshape(cover.shape)


def split_covers(n: int, test_frac: float = 1 / 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic cover-level train/test split (ids 0..n-1)."""
    rng = np.random.default_rng(seed)
    test = np.sort(rng.choice(n, size=int(round(test_frac * n)), replace=False))
    train = np.setdiff1d(np.arange(n), test)
    return train, test
