"""High-level hide / reveal API used by the CLI, GUI and tests.

Bit-stream written into the image::

    length (32 bits, big-endian, = len(packet) in bytes) || packet

where ``packet`` is the AES-256-GCM packet from :mod:`stegosentinel.crypto`.
Because the packet is ciphertext it is statistically indistinguishable from
random bits - the only thing a detector can see is the *act of embedding*,
never the content.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import crypto
from ..imageio import Carrier, check_output_path, load_carrier, save_carrier
from .methods import (METHODS, bits_to_bytes, bytes_to_bits, embed_bits,
                      extract_bits, sample_order)

LEN_BITS = 32


class CapacityError(ValueError):
    pass


class ExtractionError(Exception):
    pass


@dataclass
class HideResult:
    out_path: Path
    method: str
    payload_bytes: int
    embedded_bits: int
    capacity_bits: int

    @property
    def rate(self) -> float:
        """Embedding rate in bits per sample (bpp for gray, bits/channel for RGB)."""
        return self.embedded_bits / self.capacity_bits


@dataclass
class RevealResult:
    data: bytes
    filename: str
    method: str


def capacity_bytes(carrier: Carrier, filename: str = "") -> int:
    """Max plaintext size (before compression) that fits into ``carrier``."""
    raw = (carrier.n_samples - LEN_BITS) // 8
    return max(0, raw - crypto.OVERHEAD - 3 - len(filename.encode("utf-8")))


def hide_in_carrier(carrier: Carrier, data: bytes, passphrase: str, method: str = "lsbm",
                    filename: str = "", *, kdf_id: int | None = None,
                    rng: np.random.Generator | None = None) -> tuple[Carrier, int]:
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}', choose from {METHODS}")
    packet = crypto.encrypt(data, passphrase, filename, kdf_id=kdf_id)
    stream = struct.pack(">I", len(packet)) + packet
    bits = bytes_to_bits(stream)
    if bits.size > carrier.n_samples:
        raise CapacityError(
            f"payload needs {bits.size} bits but the image only has "
            f"{carrier.n_samples} samples (max ~{capacity_bytes(carrier, filename)} bytes)"
        )
    flat = carrier.pixels.reshape(-1)
    order = sample_order(flat.size, method, passphrase)
    new = embed_bits(flat, bits, order, method, rng=rng)
    out = Carrier(new.reshape(carrier.pixels.shape), carrier.alpha, carrier.mode)
    return out, int(bits.size)


def hide(cover_path: str | Path, data: bytes, passphrase: str, out_path: str | Path,
         method: str = "lsbm", filename: str = "", *, kdf_id: int | None = None) -> HideResult:
    """Encrypt ``data`` and embed it into the image at ``cover_path``."""
    check_output_path(out_path)          # fail fast, before the expensive KDF
    carrier = load_carrier(cover_path)
    stego, n_bits = hide_in_carrier(carrier, data, passphrase, method, filename, kdf_id=kdf_id)
    save_carrier(stego, out_path)
    return HideResult(Path(out_path), method, len(data), n_bits, carrier.n_samples)


def _try_method(flat: np.ndarray, passphrase: str, method: str) -> RevealResult | None:
    order = sample_order(flat.size, method, passphrase)
    (length,) = struct.unpack(">I", bits_to_bytes(extract_bits(flat, order, LEN_BITS)))
    if length < crypto.OVERHEAD or LEN_BITS + 8 * length > flat.size:
        return None  # not a plausible length -> nothing hidden with this method/key
    packet = bits_to_bytes(extract_bits(flat, order, 8 * length, start=LEN_BITS))
    try:
        pt = crypto.decrypt(packet, passphrase)
    except crypto.DecryptionError:
        return None
    return RevealResult(pt.data, pt.filename, method)


def reveal_from_carrier(carrier: Carrier, passphrase: str,
                        method: str | None = None) -> RevealResult:
    flat = carrier.pixels.reshape(-1)
    methods = [method] if method else ["random", "seq"]  # lsbm reads like random
    for m in methods:
        res = _try_method(flat, passphrase, "random" if m == "lsbm" else m)
        if res is not None:
            if m == "lsbm":
                res.method = "lsbm"
            elif m == "random" and method is None:
                res.method = "random|lsbm"  # indistinguishable on extraction
            return res
    raise ExtractionError(
        "no payload could be authenticated: wrong passphrase, no hidden data, "
        "or the image was modified/re-compressed"
    )


def reveal(stego_path: str | Path, passphrase: str, method: str | None = None) -> RevealResult:
    """Extract and decrypt the payload hidden in ``stego_path``.

    ``method`` may be omitted: sequential and key-seeded orders are both tried.
    (LSB replacement and LSB matching read back identically, so ``random`` and
    ``lsbm`` cannot be told apart at extraction time - and need not be.)
    """
    return reveal_from_carrier(load_carrier(stego_path), passphrase, method)
