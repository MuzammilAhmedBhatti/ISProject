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
