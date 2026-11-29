"""Feature extraction for the ML steganalysis detector ("SRM-lite").

Idea (from the Spatial Rich Model, Fridrich & Kodovsky 2012): image *content*
hides the tiny +-1 noise of embedding, so we first remove content with
high-pass filters that predict each pixel from its neighbours. What is left -
the *residual* - is mostly sensor noise, plus the stego noise if present.
Embedding changes the joint statistics of neighbouring residual values, which
we capture as co-occurrence histograms.

Pipeline for one grayscale plane ``X``::

    X --(high-pass filter F)--> R = F(X) --(quantise /q, clip to [-T, T])--> Q
      --(count triplets of neighbouring Q values)--> 125-bin co-occurrence

We use 5 residual types x 2 quantisation steps x 125 bins = 1250 features,
plus 9 "LSB-aware" scalar features (chi-square, RS, histogram pair stats).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate

from .classical import chi_square_pvalue, rs_estimate

T = 2                         # clip threshold -> values in [-2, 2] -> 5 symbols
N_SYM = 2 * T + 1
N_BINS = N_SYM ** 3           # 125 triplet bins

_KV = np.array([[-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1]], dtype=np.float64) / 12.0
_EDGE = np.array([[-1, 2, -1],
                  [2, -4, 2],
                  [-1, 2, -1]], dtype=np.float64) / 4.0

# (name, quantisation steps)
RESIDUALS = (("d1", (1, 2)), ("d2", (1, 2)), ("d3", (1, 3)),
             ("kv", (1, 2)), ("edge", (1, 2)))
SCALAR_NAMES = ("chi_p", "chi_p_half", "rs_rate", "rs_rate_lsbflip_gap",
                "pair_diff_mean", "pair_diff_std", "lsb_ones_frac",
                "lsb_hneighbour_agree", "noise_std_kv")


def _directional(x: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical 1st/2nd/3rd-order difference residuals."""
    if kind == "d1":
        return x[:, 1:] - x[:, :-1], x[1:, :] - x[:-1, :]
    if kind == "d2":
        return (x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:],
                x[:-2, :] - 2 * x[1:-1, :] + x[2:, :])
    if kind == "d3":
        return (-x[:, :-3] + 3 * x[:, 1:-2] - 3 * x[:, 2:-1] + x[:, 3:],
                -x[:-3, :] + 3 * x[1:-2, :] - 3 * x[2:-1, :] + x[3:, :])
    raise ValueError(kind)


def _quant(r: np.ndarray, q: float) -> np.ndarray:
    return (np.clip(np.rint(r / q), -T, T) + T).astype(np.int64)


def _cooc_h(qr: np.ndarray) -> np.ndarray:
    idx = qr[:, :-2] * N_SYM * N_SYM + qr[:, 1:-1] * N_SYM + qr[:, 2:]
    return np.bincount(idx.reshape(-1), minlength=N_BINS).astype(np.float64)


def _cooc_v(qr: np.ndarray) -> np.ndarray:
    return _cooc_h(qr.T)


def feature_names() -> list[str]:
    names = []
    for kind, qs in RESIDUALS:
        for q in qs:
            names += [f"{kind}_q{q}_c{i:03d}" for i in range(N_BINS)]
    return names + list(SCALAR_NAMES)


def feature_groups() -> dict[str, str]:
    """Map each feature name to a human-readable group (for explanations)."""
    groups = {}
    for name in feature_names():
        groups[name] = name if name in SCALAR_NAMES else name.split("_c")[0]
    return groups


def residual_features(plane: np.ndarray) -> np.ndarray:
    x = plane.astype(np.float64)
    feats = []
    for kind, qs in RESIDUALS:
        if kind in ("kv", "edge"):
            r = correlate(x, _KV if kind == "kv" else _EDGE, mode="reflect")
            for q in qs:
                qr = _quant(r, q)
                h = _cooc_h(qr) + _cooc_v(qr)
                feats.append(h / h.sum())
        else:
            rh, rv = _directional(x, kind)
            for q in qs:
                h = _cooc_h(_quant(rh, q)) + _cooc_v(_quant(rv, q))
                feats.append(h / h.sum())
    return np.concatenate(feats)


def scalar_features(plane: np.ndarray) -> np.ndarray:
    flat = plane.reshape(-1)
    hist = np.bincount(flat, minlength=256).astype(np.float64)
    even, odd = hist[0::2], hist[1::2]
    tot = even + odd
    m = tot > 0
    pair_diff = np.abs(even[m] - odd[m]) / tot[m] if m.any() else np.zeros(1)
    # Plain RS quadratic (no saturation fallback): keeps the feature vector identical to
    # the one the shipped models were trained on (CLAUDE.md invariant 4).
    rs = rs_estimate(plane, saturation_fallback=False)
    rs_flip = rs_estimate(plane ^ 1, saturation_fallback=False)
    lsb = plane & 1
    kv = correlate(plane.astype(np.float64), _KV, mode="reflect")
    return np.array([
        chi_square_pvalue(flat),
        chi_square_pvalue(flat[: flat.size // 2]),
        rs,
        rs_flip - rs,
        float(pair_diff.mean()),
        float(pair_diff.std()),
        float(lsb.mean()),
        float((lsb[:, 1:] == lsb[:, :-1]).mean()),
        float(kv.std()),
    ])


def extract_features(plane: np.ndarray) -> np.ndarray:
    """Full feature vector (1259 floats) for one 2-D uint8 plane."""
    if plane.ndim != 2:
        raise ValueError("extract_features expects a 2-D (single-channel) plane")
    return np.concatenate([residual_features(plane), scalar_features(plane)]).astype(np.float32)


N_FEATURES = len(feature_names())
