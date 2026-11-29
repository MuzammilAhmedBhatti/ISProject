"""The three embedding methods, from least to most stealthy.

All methods work on a flat uint8 array of *samples* (pixel channel values) and
a flat array of bits (0/1, uint8). They return a new array; the input is never
modified.

=============  =================  ==================================================
method         sample order       how a bit is written
=============  =================  ==================================================
``seq``        0, 1, 2, ...        LSB replacement: ``x = (x & ~1) | bit``
``random``     key-seeded perm.   LSB replacement
``lsbm``       key-seeded perm.   LSB *matching*: if LSB != bit, randomly +1 or -1
=============  =================  ==================================================

Why it matters for detection:

* LSB **replacement** only ever maps 2k <-> 2k+1. This makes the histogram
  counts of each "pair of values" converge to their mean, which is exactly
  what the chi-square attack and RS analysis measure.
* Sequential order also concentrates the changes at the top of the image, so
  a prefix chi-square scan finds a sharp edge where the payload ends.
* LSB **matching** (+-1 embedding) changes 2k+1 to 2k+2 just as often as to 2k,
  so the pair-of-values artefact disappears. It only adds a small amount of
  noise, which needs a trained (ML) detector to catch.
"""

from __future__ import annotations

import hashlib

import numpy as np

METHODS = ("seq", "random", "lsbm")
POSITION_SALT = b"StegoSentinel/v1/positions"
POSITION_ITERATIONS = 200_000


def position_seed(passphrase: str) -> int:
    """Turn a passphrase into a 64-bit seed for the pixel-order permutation.

    A *fixed* salt is unavoidable here: the extractor must find the positions
    before it can read anything (including a random salt) out of the image.
    The PBKDF2 stretching still makes brute-forcing the positions expensive,
    and the payload itself is protected separately by a salted Argon2/AES-GCM.
    """
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), POSITION_SALT,
                             POSITION_ITERATIONS, dklen=8)
    return int.from_bytes(dk, "big")


def sample_order(n_samples: int, method: str, passphrase: str | None) -> np.ndarray:
    """Return the order in which samples are visited by ``method``."""
    if method == "seq":
        return np.arange(n_samples, dtype=np.int64)
    if method in ("random", "lsbm"):
        if not passphrase:
            raise ValueError(f"method '{method}' needs a passphrase to seed positions")
        rng = np.random.Generator(np.random.PCG64(position_seed(passphrase)))
        return rng.permutation(n_samples)
    raise ValueError(f"unknown method '{method}', choose from {METHODS}")


def embed_bits(samples: np.ndarray, bits: np.ndarray, order: np.ndarray,
               method: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Write ``bits`` into ``samples`` at the positions ``order[:len(bits)]``."""
    if bits.size > samples.size:
        raise ValueError("payload larger than cover capacity")
    out = samples.copy()
    idx = order[: bits.size]
    cur = out[idx]
    bits = bits.astype(np.uint8)

    if method in ("seq", "random"):
        out[idx] = (cur & 0xFE) | bits
        return out

    if method == "lsbm":
        rng = rng or np.random.default_rng()
        mismatch = (cur & 1) != bits
        step = rng.choice(np.array([-1, 1], dtype=np.int16), size=bits.size)
        # At the range edges only one direction is possible.
        step[cur == 0] = 1
        step[cur == 255] = -1
        new = cur.astype(np.int16) + np.where(mismatch, step, 0)
        out[idx] = new.astype(np.uint8)
        return out

    raise ValueError(f"unknown method '{method}'")


def extract_bits(samples: np.ndarray, order: np.ndarray, n_bits: int,
                 start: int = 0) -> np.ndarray:
    """Read ``n_bits`` LSBs following ``order`` starting at ``order[start]``."""
    if start + n_bits > samples.size:
        raise ValueError("requested more bits than the image holds")
    return (samples[order[start:start + n_bits]] & 1).astype(np.uint8)


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()
