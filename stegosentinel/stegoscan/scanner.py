"""StegoScan - score images for hidden data, scan folders, quarantine hits.

Decision logic for one image
----------------------------
1. Load the raw colour planes (1 for gray, 3 for RGB). Never convert RGB to
   gray first: that averages the LSB plane away.
2. Classical tests on the raw sample stream:
   * chi-square prefix scan  -> catches *sequential* LSB replacement and
     gives the length of the payload;
   * RS analysis per plane   -> estimates the LSB-replacement rate.
3. ML detector (LightGBM on SRM-lite features) per plane; the image score is
   the max over planes (a payload spread over R, G, B shows in every plane).
4. Optional CNN score (if PyTorch and a trained model are available).
5. ``score = max(ml, rs_override)``; verdict: ``>= threshold`` (5 % FPR on
   validation covers) -> STEGO, ``>= suspicious_threshold`` (10 % FPR) ->
   SUSPICIOUS, else CLEAN.

Domain guard
------------
The ML models (and their thresholds) were learned on grayscale BOSSbase
photos. On real *colour* photos (tested: Kodak set) the LightGBM model flagged
21/24 clean images - classic cover-source mismatch - while RS analysis stayed
reliable (0/24 false alarms) because it measures a property of LSB replacement
itself rather than a learned notion of "normal noise". Therefore:

* **in-domain** (single-channel / grayscale images): rules 1-5 above;
* **out-of-domain** (colour images): the verdict is based on RS only, mapped
  onto the same score scale (RS 0.10 -> suspicious threshold, RS 0.15 ->
  STEGO threshold); ML/CNN scores are still computed and reported, marked as
  not used. ``trust_ml=True`` (CLI ``--trust-ml``) restores ML voting.

Consequence, stated plainly: LSB *matching* in colour photos is not detected
by the default decision, because no detector we have is calibrated for it.

Why chi-square does not vote: on the BOSSbase training covers ~10 % of
*clean* images already have a whole-image p > 0.6 and 5 % have p > 0.96
(downsampled photos have smooth histograms). It is reported as supporting
evidence and used for the sequential-length estimate, but a decision rule on
it would mean ~1 in 3 false alarms (measured: FPR 0.33). RS analysis is far
better behaved: a rate above ``RS_OVERRIDE`` (the 99th percentile of clean
training covers) flags the image on its own.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..imageio import iter_images, load_carrier
from .classical import chi_square_attack, rs_block_map, rs_estimate
from .features import extract_features
from .models import DEFAULT_MODEL, Detector

# Calibrated on clean BOSSbase *training* covers (see docs/modules/stegoscan_classical.md).
CHI_STRONG = 0.99          # chi-square p reported as (weak) evidence above this
SEQ_MIN_LEN = 0.05         # prefix run reported as a possible sequential payload
RS_STRONG = 0.15           # RS rate reported as evidence (clean 95th pct ~0.09)
RS_OVERRIDE = 0.25         # RS rate that flags on its own   (clean 99th pct ~0.26)
RS_SUSPICIOUS_OOD = 0.10   # out-of-domain: RS rate mapped to the SUSPICIOUS threshold
RS_SATURATE_OOD = 0.40     # out-of-domain: RS rate mapped to score 1.0


@dataclass
class ScanResult:
    path: str
    sha256: str
    width: int
    height: int
    channels: int
    verdict: str
    score: float
    ml_probability: float | None
    cnn_probability: float | None
    estimated_rate: float | None          # bits per sample
    estimated_payload_bytes: int | None
    chi_square_p: float
    seq_length_estimate: float
    rs_rate: float
    rs_rate_per_plane: list[float]
    in_domain: bool = True                # image resembles the ML training data (grayscale)
    decision_basis: str = "ml+rs"         # "ml+rs" | "rs-only (out of domain)" | "rs-only (no model)"
    reasons: list[str] = field(default_factory=list)
    explanation: list[dict] = field(default_factory=list)
    scan_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StegoScanner:
    def __init__(self, model_path: str | Path | None = DEFAULT_MODEL, use_cnn: bool = False,
                 cnn_path: str | Path | None = None, threshold: float | None = None,
                 trust_ml: bool = False):
        self._config = {"model_path": model_path, "use_cnn": use_cnn, "cnn_path": cnn_path,
                        "threshold": threshold, "trust_ml": trust_ml}
        self.trust_ml = trust_ml
        self.detector = None
        if model_path and Path(model_path).exists():
            self.detector = Detector.load(model_path)
        self.cnn = None
        if use_cnn:
            from .cnn import DEFAULT_CNN, CNNDetector
            p = Path(cnn_path or DEFAULT_CNN)
            if not p.exists():
                warnings.warn(f"CNN model {p} not found - continuing without the CNN")
            else:
                try:
                    self.cnn = CNNDetector.load(p)
                except ImportError as exc:      # torch is optional
                    warnings.warn(f"{exc} - continuing without the CNN")
        if self.detector is not None:
            self.threshold = self.detector.threshold
            self.suspicious_threshold = self.detector.suspicious_threshold
        else:
            self.threshold, self.suspicious_threshold = 0.5, 0.4
        if threshold is not None:          # user override keeps the same band width
            gap = self.threshold - self.suspicious_threshold
            self.threshold = threshold
            self.suspicious_threshold = max(0.0, threshold - gap)

    # ----------------------------------------------------------- one image
    def scan_image(self, path: str | Path, explain: bool = True) -> ScanResult:
        path = Path(path)
        t0 = time.perf_counter()
        carrier = load_carrier(path)
        px = carrier.pixels
        planes = [px] if px.ndim == 2 else [px[..., i] for i in range(px.shape[2])]
        h, w = planes[0].shape
        reasons: list[str] = []
        in_domain = len(planes) == 1
        ml_votes = self.detector is not None and (in_domain or self.trust_ml)

        # Classical tests - stream in the same raster order StegoKit uses.
        chi = chi_square_attack(px.reshape(-1))
        rs_planes = [rs_estimate(p) for p in planes]
        rs_mean = float(np.mean(rs_planes))
        classical = 0.0
        if chi.p_full > CHI_STRONG:
            reasons.append(f"chi-square p={chi.p_full:.3f}: LSB pairs look equalised "
                           f"(weak evidence on its own)")
        if chi.seq_length_estimate >= SEQ_MIN_LEN and chi.p_curve[0] > CHI_STRONG:
            reasons.append(f"chi-square prefix scan: possible sequential payload in the first "
                           f"~{chi.seq_length_estimate:.0%} of the image")
        if rs_mean > RS_STRONG:
            reasons.append(f"RS analysis: ~{rs_mean:.2f} bits/sample LSB replacement")
        if rs_mean > RS_OVERRIDE:
            classical = float(np.clip(0.75 + rs_mean, 0, 0.999))

        # ML detector (+ CNN): whole plane for small images, a tile grid for large ones.
        units, top = _analysis_units(planes)
        ml_p = rate = None
        explanation: list[dict] = []
        if self.detector is not None:
            feats = np.stack([extract_features(u) for u, _ in units])
            probs = self.detector.predict_proba(feats)
            ml_p, k = _aggregate(probs, units, top, len(planes))
            rate = float(np.mean(self.detector.predict_rate(feats)))
            if ml_p >= self.threshold and ml_votes:
                reasons.append(f"ML detector: p(stego)={ml_p:.2f}"
                               + (f" (strongest in channel {'RGB'[k]})" if len(planes) == 3 else ""))
            elif not ml_votes:
                reasons.append(f"ML p(stego)={ml_p:.2f} not used: colour image, unlike the grayscale "
                               f"training data (ML is unreliable here; verdict from RS analysis)")
            if explain:
                best = int(np.argmax(probs))
                explanation = self.detector.explain(feats[best])

        cnn_p = None
        if self.cnn is not None:
            cprobs = self.cnn.predict_proba(np.stack([u for u, _ in units]))
            cnn_p, _ = _aggregate(cprobs, units, top, len(planes))
            if cnn_p >= self.cnn.threshold:
                reasons.append(f"CNN detector: p(stego)={cnn_p:.2f}")

        if ml_votes:
            score, basis = max(classical, ml_p or 0.0), "ml+rs"
        else:
            # RS-only decision, mapped onto the same score scale as the ML threshold.
            score = float(np.interp(rs_mean, [0.0, RS_SUSPICIOUS_OOD, RS_STRONG, RS_SATURATE_OOD],
                                    [0.0, self.suspicious_threshold, self.threshold, 1.0]))
            basis = "rs-only (out of domain)" if self.detector is not None else "rs-only (no model)"
            if self.detector is None:   # keep the old classical behaviour without a model
                score = max(score, classical)
        if score >= self.threshold:
            verdict = "STEGO"
        elif score >= self.suspicious_threshold:
            verdict = "SUSPICIOUS"
        else:
            verdict = "CLEAN"

        # Best available rate estimate: RS is accurate for LSB replacement.
        if rs_mean > RS_STRONG or not ml_votes:
            rate = rs_mean
        payload = int(rate * px.size / 8) if (rate is not None and verdict != "CLEAN") else None

        return ScanResult(
            path=str(path), sha256=sha256_file(path), width=w, height=h, channels=len(planes),
            verdict=verdict, score=round(score, 4),
            ml_probability=None if ml_p is None else round(ml_p, 4),
            cnn_probability=None if cnn_p is None else round(cnn_p, 4),
            estimated_rate=None if rate is None else round(rate, 4),
            estimated_payload_bytes=payload,
            chi_square_p=round(chi.p_full, 4), seq_length_estimate=round(chi.seq_length_estimate, 3),
            rs_rate=round(rs_mean, 4), rs_rate_per_plane=[round(r, 4) for r in rs_planes],
            in_domain=in_domain, decision_basis=basis, reasons=reasons, explanation=explanation,
            scan_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    def suspicion_map(self, path: str | Path, block: int = 32) -> np.ndarray:
        """Per-block RS rate (max over planes): where in the image is the payload?"""
        px = load_carrier(path).pixels
        planes = [px] if px.ndim == 2 else [px[..., i] for i in range(px.shape[2])]
        return np.max([rs_block_map(p, block) for p in planes], axis=0)

    # ------------------------------------------------------------- folders
    def scan_folder(self, folder: str | Path, workers: int | None = None,
                    recursive: bool = True) -> list[ScanResult]:
        paths = list(iter_images(folder, recursive))
        if workers == 1 or len(paths) < 8:
            return [self._safe_scan(p) for p in paths]
        # "spawn", not "fork": forking after LightGBM/OpenMP threads exist can deadlock.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(self._config,)) as ex:
            return list(ex.map(_worker_scan, paths, chunksize=4))

    def _safe_scan(self, p: Path) -> ScanResult:
        try:
            return self.scan_image(p)
        except Exception as exc:  # unreadable / corrupt files are reported, not fatal
            return ScanResult(str(p), sha256_file(p), 0, 0, 0, "ERROR", 0.0, None, None, None,
                              None, 0.0, 0.0, 0.0, [], error=f"{type(exc).__name__}: {exc}")


# Planes up to this many pixels are analysed whole (the evaluation regime: 256x256).
WHOLE_PLANE_MAX = 512 * 512
TILE = 256
GRID = 4


def _analysis_units(planes: list[np.ndarray]) -> tuple[list[tuple[np.ndarray, int]], np.ndarray]:
    """Split planes into what the ML models score: ``[(array, plane_index)]``.

    Small planes are scored whole. Large ones (e.g. a 12-MP photo, where whole-
    plane features take ~10 s each) are scored on a 4x4 grid of 256x256 tiles,
    the size the models were trained on. Tiles are evenly spread and the first
    row starts at the top edge, where sequential embedding begins.
    Returns the units and a boolean mask marking top-row tiles.
    """
    units, top = [], []
    for pi, p in enumerate(planes):
        h, w = p.shape
        if h * w <= WHOLE_PLANE_MAX or h < TILE or w < TILE:
            units.append((p, pi)); top.append(True)
            continue
        ys = np.linspace(0, h - TILE, GRID).astype(int)
        xs = np.linspace(0, w - TILE, GRID).astype(int)
        for r, y in enumerate(ys):
            for x in xs:
                units.append((p[y:y + TILE, x:x + TILE], pi)); top.append(r == 0)
    return units, np.array(top)


def _aggregate(probs: np.ndarray, units, top: np.ndarray, n_planes: int) -> tuple[float, int]:
    """Image score = max over planes of max(mean of all tiles, mean of top-row tiles).

    Averaging tiles (instead of taking the max of 16) keeps the false-alarm rate
    close to the calibrated single-image rate; the top-row mean catches a
    sequential payload that only occupies the start of the image.
    """
    plane_idx = np.array([pi for _, pi in units])
    scores = []
    for pi in range(n_planes):
        m = plane_idx == pi
        scores.append(max(probs[m].mean(), probs[m & top].mean()))
    k = int(np.argmax(scores))
    return float(scores[k]), k


_WORKER: StegoScanner | None = None


def _init_worker(config: dict):
    global _WORKER
    _WORKER = StegoScanner(**config)
    if _WORKER.detector is not None:          # one OpenMP thread per worker process
        _WORKER.detector.clf.set_params(n_jobs=1)
        if _WORKER.detector.reg is not None:
            _WORKER.detector.reg.set_params(n_jobs=1)


def _worker_scan(p: Path) -> ScanResult:
    return _WORKER._safe_scan(p)


def quarantine(results: list[ScanResult], dest: str | Path, move: bool = False,
               include_suspicious: bool = False) -> list[dict]:
    """Copy (or move) flagged images into ``dest``; returns a manifest.

    Files are renamed ``<sha256[:12]>_<name>`` so that identically named files
    from different folders never collide, and the SHA-256 recorded at scan
    time is re-checked so the evidence is provably the file that was scanned.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    flagged = {"STEGO", "SUSPICIOUS"} if include_suspicious else {"STEGO"}
    manifest = []
    for r in results:
        if r.verdict not in flagged:
            continue
        src = Path(r.path)
        target = dest / f"{r.sha256[:12]}_{src.name}"
        (shutil.move if move else shutil.copy2)(src, target)
        manifest.append({"original": str(src), "quarantined": str(target), "sha256": r.sha256,
                         "integrity_ok": sha256_file(target) == r.sha256,
                         "verdict": r.verdict, "score": r.score, "action": "moved" if move else "copied"})
    return manifest
