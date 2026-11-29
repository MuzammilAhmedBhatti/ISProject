import json
from pathlib import Path

import numpy as np
import pytest

from stegosentinel.stegoscan.classical import chi_square_attack, chi_square_pvalue, rs_estimate
from stegosentinel.stegoscan.dataset import make_stego
from stegosentinel.stegoscan.features import N_FEATURES, extract_features, feature_names
from stegosentinel.stegoscan.report import write_report
from stegosentinel.stegoscan.scanner import StegoScanner, quarantine
from stegosentinel.imageio import load_gray

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "covers"


@pytest.fixture
def cover():
    # Real photo (BOSSbase test split): synthetic noise images have unnaturally
    # smooth histograms that fool the chi-square test.
    return load_gray(SAMPLES / "boss_00003.png")


def test_chi_square_flags_full_lsb_replacement(cover):
    assert chi_square_pvalue(cover) < 0.05
    assert chi_square_pvalue(make_stego(cover, "random", 1.0, 1)) > 0.9


def test_chi_square_estimates_sequential_length(cover):
    res = chi_square_attack(make_stego(cover, "seq", 0.4, 1))
    # The cumulative prefix curve overshoots (the payload dominates later prefixes too),
    # so the estimate is an upper-biased bound - see docs/modules/stegoscan_classical.md.
    assert 0.3 <= res.seq_length_estimate <= 0.7


def test_rs_estimates_rate(cover):
    assert rs_estimate(cover) < 0.1
    est = rs_estimate(make_stego(cover, "random", 0.4, 2))
    assert 0.25 < est < 0.55


def test_features_shape_and_finite(cover):
    f = extract_features(cover)
    assert f.shape == (N_FEATURES,) == (len(feature_names()),)
    assert np.isfinite(f).all()


def test_classical_scan_without_model(tmp_path, cover):
    from PIL import Image
    Image.fromarray(cover).save(tmp_path / "clean.png")
    Image.fromarray(make_stego(cover, "seq", 0.5, 3)).save(tmp_path / "stego.png")
    sc = StegoScanner(model_path=None)
    clean = sc.scan_image(tmp_path / "clean.png")
    stego = sc.scan_image(tmp_path / "stego.png")
    assert clean.verdict == "CLEAN"
    assert stego.verdict == "STEGO" and stego.reasons

    results = sc.scan_folder(tmp_path, workers=1)
    manifest = quarantine(results, tmp_path / "q")
    assert len(manifest) == 1 and manifest[0]["integrity_ok"]
    paths = write_report(results, tmp_path / "rep", tmp_path, sc.threshold, manifest)
    data = json.loads(paths["json"].read_text())
    assert data["summary"]["total"] == 2 and paths["html"].exists()


def test_rs_handles_full_capacity_embedding():
    # Regression: the RS quadratic degenerates near 100 % embedding and used to return 0.
    x = load_gray(SAMPLES / "boss_00001.png")
    assert rs_estimate(make_stego(x, "random", 1.0, 1)) > 0.8
    assert rs_estimate(x) < 0.1


def test_suspicion_map_lights_up_sequential_payload(tmp_path):
    from PIL import Image
    x = load_gray(SAMPLES / "boss_00003.png")
    Image.fromarray(make_stego(x, "seq", 0.5, 1)).save(tmp_path / "s.png")
    heat = StegoScanner(model_path=None).suspicion_map(tmp_path / "s.png", block=64)
    assert heat[0].mean() > 0.6           # top rows: fully embedded
    assert heat[-1].mean() < 0.2          # bottom rows: untouched


def _colour_from_samples(names):
    return np.dstack([load_gray(SAMPLES / n) for n in names])


def test_domain_guard_colour_images_use_rs_only(tmp_path):
    from PIL import Image
    rgb = _colour_from_samples(["boss_00003.png", "boss_00011.png", "boss_00016.png"])
    Image.fromarray(rgb).save(tmp_path / "clean_rgb.png")
    Image.fromarray(make_stego(rgb, "random", 0.4, 5)).save(tmp_path / "stego_rgb.png")
    sc = StegoScanner()                          # with the shipped model
    clean = sc.scan_image(tmp_path / "clean_rgb.png")
    stego = sc.scan_image(tmp_path / "stego_rgb.png")
    assert not clean.in_domain and clean.decision_basis.startswith("rs-only")
    assert clean.verdict == "CLEAN"
    assert stego.verdict == "STEGO"
    gray = sc.scan_image(SAMPLES / "boss_00003.png")
    assert gray.in_domain and gray.decision_basis == "ml+rs"
    trusted = StegoScanner(trust_ml=True).scan_image(tmp_path / "clean_rgb.png")
    assert trusted.decision_basis == "ml+rs"


def test_large_images_are_tiled():
    from stegosentinel.stegoscan.scanner import _analysis_units
    units, top = _analysis_units([np.zeros((1024, 1536), np.uint8)])
    assert len(units) == 16 and top.sum() == 4
    assert all(u.shape == (256, 256) for u, _ in units)
    units, top = _analysis_units([np.zeros((256, 256), np.uint8)] * 3)
    assert len(units) == 3 and top.all()


def test_chi_square_single_pass_matches_naive(cover):
    stego = make_stego(cover, "seq", 0.3, 4).reshape(-1)
    fr = np.linspace(0.01, 1, 100)
    naive = [chi_square_pvalue(stego[: max(64, int(f * stego.size))]) for f in fr]
    assert np.allclose(chi_square_attack(stego).p_curve, naive)
