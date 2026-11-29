"""Authenticated encryption layer for StegoKit.

Every payload is encrypted with AES-256-GCM before it touches a single pixel.
The 256-bit key is derived from a passphrase with Argon2id (default) or
PBKDF2-HMAC-SHA256 (fallback / compatibility).

Packet layout (all integers big-endian)::

    +---------+--------+-----------+-----------+------------------------+
    | version | kdf_id | salt (16) | nonce(12) | ciphertext || tag (16) |
    |   1 B   |  1 B   |           |           |                        |
    +---------+--------+-----------+-----------+------------------------+

The first 30 bytes (version, kdf_id, salt, nonce) are passed to GCM as
*associated data*, so tampering with any header byte also breaks the tag.

The plaintext that is encrypted is itself a small structure::

    flags (1 B) | name_len (2 B) | file name (UTF-8) | data

``flags`` bit 0 = data was zlib-compressed before encryption.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

VERSION = 1
KDF_PBKDF2 = 1
KDF_ARGON2ID = 2

SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
HEADER_LEN = 1 + 1 + SALT_LEN + NONCE_LEN
OVERHEAD = HEADER_LEN + TAG_LEN  # bytes added on top of the plaintext

PBKDF2_ITERATIONS = 600_000  # OWASP 2023 recommendation for SHA-256
ARGON2_TIME_COST = 3
ARGON2_MEMORY_KIB = 64 * 1024  # 64 MiB
ARGON2_PARALLELISM = 4

FLAG_COMPRESSED = 0x01


class DecryptionError(Exception):
    """Wrong passphrase, corrupted image, or tampered payload."""


def _argon2_available() -> bool:
    try:
        import argon2.low_level  # noqa: F401
    except ImportError:
        return False
    return True


def derive_key(passphrase: str, salt: bytes, kdf_id: int = KDF_ARGON2ID) -> bytes:
    """Derive a 32-byte AES key from ``passphrase`` and ``salt``."""
    secret = passphrase.encode("utf-8")
    if kdf_id == KDF_ARGON2ID:
        from argon2.low_level import Type, hash_secret_raw

        return hash_secret_raw(
            secret,
            salt,
            time_cost=ARGON2_TIME_COST,
            memory_cost=ARGON2_MEMORY_KIB,
            parallelism=ARGON2_PARALLELISM,
            hash_len=32,
            type=Type.ID,
        )
    if kdf_id == KDF_PBKDF2:
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt,
                         iterations=PBKDF2_ITERATIONS)
        return kdf.derive(secret)
    raise ValueError(f"unknown KDF id {kdf_id}")


def default_kdf() -> int:
    return KDF_ARGON2ID if _argon2_available() else KDF_PBKDF2


@dataclass
class Plaintext:
    data: bytes
    filename: str = ""


def _pack_plaintext(pt: Plaintext, compress: bool) -> bytes:
    data = pt.data
    flags = 0
    if compress:
        packed = zlib.compress(data, 9)
        if len(packed) < len(data):
            data, flags = packed, FLAG_COMPRESSED
    name = pt.filename.encode("utf-8")[:65535]
    return struct.pack(">BH", flags, len(name)) + name + data


def _unpack_plaintext(raw: bytes) -> Plaintext:
    flags, name_len = struct.unpack(">BH", raw[:3])
    name = raw[3:3 + name_len].decode("utf-8", errors="replace")
    data = raw[3 + name_len:]
    if flags & FLAG_COMPRESSED:
        data = zlib.decompress(data)
    return Plaintext(data=data, filename=name)


def encrypt(data: bytes, passphrase: str, filename: str = "", *,
            kdf_id: int | None = None, compress: bool = True) -> bytes:
    """Encrypt ``data`` and return a self-describing packet."""
    kdf_id = default_kdf() if kdf_id is None else kdf_id
    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    header = struct.pack(">BB", VERSION, kdf_id) + salt + nonce
    key = derive_key(passphrase, salt, kdf_id)
    body = _pack_plaintext(Plaintext(data, filename), compress)
    return header + AESGCM(key).encrypt(nonce, body, header)


def decrypt(packet: bytes, passphrase: str) -> Plaintext:
    """Decrypt a packet produced by :func:`encrypt`.

    Raises :class:`DecryptionError` if the passphrase is wrong or any byte of
    the packet was modified (GCM tag check).
    """
    if len(packet) < OVERHEAD:
        raise DecryptionError("packet too short")
    version, kdf_id = struct.unpack(">BB", packet[:2])
    if version != VERSION:
        raise DecryptionError(f"unsupported packet version {version}")
    if kdf_id not in (KDF_PBKDF2, KDF_ARGON2ID):
        raise DecryptionError("unknown key-derivation function")
    salt = packet[2:2 + SALT_LEN]
    nonce = packet[2 + SALT_LEN:HEADER_LEN]
    header = packet[:HEADER_LEN]
    key = derive_key(passphrase, salt, kdf_id)
    try:
        body = AESGCM(key).decrypt(nonce, packet[HEADER_LEN:], header)
    except InvalidTag as exc:
        raise DecryptionError(
            "authentication failed: wrong passphrase or the image was modified"
        ) from exc
    return _unpack_plaintext(body)
