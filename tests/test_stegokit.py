import numpy as np
import pytest
from PIL import Image

from stegosentinel import crypto
from stegosentinel.imageio import load_carrier
from stegosentinel.stegokit import CapacityError, ExtractionError, capacity_bytes, hide, reveal
from stegosentinel.stegokit.methods import embed_bits, sample_order

KDF = crypto.KDF_PBKDF2  # faster in tests


@pytest.mark.parametrize("method", ["seq", "random", "lsbm"])
@pytest.mark.parametrize("cover", ["rgb_cover", "gray_cover", "rgba_cover"])
def test_hide_reveal_roundtrip(tmp_path, request, method, cover):
    cover = request.getfixturevalue(cover)
    secret = np.random.default_rng(3).bytes(900)
    out = tmp_path / f"stego_{method}.png"
    res = hide(cover, secret, "pw", out, method, "secret.bin", kdf_id=KDF)
    assert 0 < res.rate < 1
    got = reveal(out, "pw")
    assert got.data == secret and got.filename == "secret.bin"
    got2 = reveal(out, "pw", method)
    assert got2.data == secret


@pytest.mark.parametrize("method", ["seq", "random", "lsbm"])
def test_wrong_key_fails(tmp_path, rgb_cover, method):
    out = tmp_path / "s.png"
    hide(rgb_cover, b"hello", "right", out, method, kdf_id=KDF)
    with pytest.raises(ExtractionError):
        reveal(out, "wrong")


def test_tampered_image_detected(tmp_path, rgb_cover):
    out = tmp_path / "s.png"
    hide(rgb_cover, b"x" * 200, "pw", out, "seq", kdf_id=KDF)
    arr = np.array(Image.open(out))
    arr[0, 40, 0] ^= 1        # flip one payload LSB
    Image.fromarray(arr).save(out)
    with pytest.raises(ExtractionError):
        reveal(out, "pw")


def test_changes_are_at_most_one_level(tmp_path, rgb_cover):
    out = tmp_path / "s.png"
    hide(rgb_cover, b"y" * 1000, "pw", out, "lsbm", kdf_id=KDF)
    a = np.array(Image.open(rgb_cover), int)
    b = np.array(Image.open(out), int)
    assert np.abs(a - b).max() == 1


def test_alpha_preserved(tmp_path, rgba_cover):
    out = tmp_path / "s.png"
    hide(rgba_cover, b"z" * 100, "pw", out, "random", kdf_id=KDF)
    assert (np.array(Image.open(out))[..., 3] == 200).all()


def test_capacity_error(tmp_path, gray_cover):
    cap = capacity_bytes(load_carrier(gray_cover))
    rnd = np.random.default_rng(0).bytes(cap + 100)   # incompressible
    with pytest.raises(CapacityError):
        hide(gray_cover, rnd, "pw", tmp_path / "s.png", kdf_id=KDF)


def test_refuses_lossy_output(tmp_path, rgb_cover):
    with pytest.raises(ValueError):
        hide(rgb_cover, b"a", "pw", tmp_path / "s.jpg", kdf_id=KDF)


def test_lsbm_preserves_value_range():
    samples = np.array([0, 255] * 500, np.uint8)
    order = sample_order(samples.size, "lsbm", "k")
    bits = np.tile([1, 0], 500).astype(np.uint8)
    out = embed_bits(samples, bits, order, "lsbm")
    assert out.min() >= 0 and out.max() <= 255
    assert ((out[order[:1000]] & 1) == bits).all()


def test_positions_depend_on_key():
    a, b = sample_order(1000, "random", "k1"), sample_order(1000, "random", "k2")
    assert not np.array_equal(a, b)
    assert np.array_equal(a, sample_order(1000, "random", "k1"))
