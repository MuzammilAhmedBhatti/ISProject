import pytest

from stegosentinel import crypto


@pytest.mark.parametrize("kdf", [crypto.KDF_PBKDF2, crypto.KDF_ARGON2ID])
def test_roundtrip(kdf):
    pkt = crypto.encrypt(b"top secret" * 50, "correct horse", "a.txt", kdf_id=kdf)
    pt = crypto.decrypt(pkt, "correct horse")
    assert pt.data == b"top secret" * 50 and pt.filename == "a.txt"


def test_wrong_passphrase_rejected():
    pkt = crypto.encrypt(b"data", "right", kdf_id=crypto.KDF_PBKDF2)
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt(pkt, "wrong")


@pytest.mark.parametrize("pos", [0, 5, 20, crypto.HEADER_LEN + 2, -1])
def test_any_tampered_byte_rejected(pos):
    pkt = bytearray(crypto.encrypt(b"data", "pw", kdf_id=crypto.KDF_PBKDF2))
    pkt[pos] ^= 0x01
    with pytest.raises(crypto.DecryptionError):
        crypto.decrypt(bytes(pkt), "pw")


def test_fresh_salt_and_nonce_each_time():
    a = crypto.encrypt(b"same", "pw", kdf_id=crypto.KDF_PBKDF2)
    b = crypto.encrypt(b"same", "pw", kdf_id=crypto.KDF_PBKDF2)
    assert a != b and a[2:30] != b[2:30]


def test_compression_is_used_for_redundant_data():
    pkt = crypto.encrypt(b"A" * 10_000, "pw", kdf_id=crypto.KDF_PBKDF2)
    assert len(pkt) < 1000
