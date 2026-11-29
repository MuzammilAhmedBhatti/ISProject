"""Classical (non-ML) statistical steganalysis: chi-square attack and RS analysis.

Both tests exploit the asymmetry of LSB *replacement*: a value 2k can only
become 2k+1 and vice-versa. Neither is designed for LSB matching, which is the
point of the generalisation experiment in the evaluation.

References
----------
* A. Westfeld, A. Pfitzmann, "Attacks on Steganographic Systems", IH 1999.
* J. Fridrich, M. Goljan, R. Du, "Reliable Detection of LSB Steganography in
  Color and Grayscale Images", ACM MM&Sec 2001.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


# --------------------------------------------------------------------------- #
# Chi-square (pairs of values) attack
# --------------------------------------------------------------------------- #
def chi_square_pvalue(samples: np.ndarray, min_count: int = 4) -> float:
    """Probability that ``samples`` carry LSB-replacement embedding.

    After full-capacity LSB replacement, the histogram counts of each pair of
    values (2k, 2k+1) become (almost) equal. We test the observed even counts
    against the expected mean of each pair. A *high* p-value means the counts
    fit the "embedded" model, i.e. the image is suspicious.
    """
    hist = np.bincount(samples.reshape(-1), minlength=256).astype(np.float64)
    even, odd = hist[0::2], hist[1::2]
    expected = (even + odd) / 2.0
    keep = expected > min_count
    k = int(keep.sum())
    if k == 0:
        return 0.0
    stat = float((((even[keep] - expected[keep]) ** 2) / expected[keep]).sum())
    return float(chi2.sf(stat, df=max(1, k - 1)))


@dataclass
class ChiSquareResult:
    p_full: float                 # p-value on the whole image
    p_curve: np.ndarray           # p-value on growing prefixes (1%, 2%, ... 100%)
    seq_length_estimate: float    # fraction of samples estimated to be used by sequential embedding


def chi_square_attack(samples: np.ndarray, steps: int = 100) -> ChiSquareResult:
    """Run the chi-square test on growing prefixes of the sample stream.

    Sequential embedding produces a curve that stays near 1 and then falls
    off a cliff where the message ends; the cliff gives a length estimate.
    """
    flat = samples.reshape(-1)
    n = flat.size
    fracs = np.linspace(1.0 / steps, 1.0, steps)
    curve = np.array([chi_square_pvalue(flat[: max(64, int(f * n))]) for f in fracs])
    above = np.nonzero(curve > 0.5)[0]
    # Contiguous run from the start = sequential payload.
    length = 0.0
    if above.size and above[0] == 0:
        breaks = np.nonzero(np.diff(above) != 1)[0]
        last = above[breaks[0]] if breaks.size else above[-1]
        length = float(fracs[last])
    return ChiSquareResult(float(curve[-1]), curve, length)


# --------------------------------------------------------------------------- #
# RS analysis
# --------------------------------------------------------------------------- #
_MASK = np.array([0, 1, 1, 0])


def _flip_pos(x: np.ndarray) -> np.ndarray:       # F1 : 0<->1, 2<->3, ...
    return x ^ 1


def _flip_neg(x: np.ndarray) -> np.ndarray:       # F-1: -1<->0, 1<->2, ...
    return ((x + 1) ^ 1) - 1


def _smoothness(g: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(g, axis=1)).sum(axis=1)


def _rs_counts(groups: np.ndarray) -> tuple[float, float, float, float]:
    f0 = _smoothness(groups)
    m = _MASK.astype(bool)
    gp = groups.copy()
    gp[:, m] = _flip_pos(groups[:, m])
    gn = groups.copy()
    gn[:, m] = _flip_neg(groups[:, m])
    fp, fn = _smoothness(gp), _smoothness(gn)
    n = float(groups.shape[0])
    return ((fp > f0).sum() / n, (fp < f0).sum() / n,
            (fn > f0).sum() / n, (fn < f0).sum() / n)


def rs_estimate(plane: np.ndarray) -> float:
    """Estimate the LSB-replacement embedding rate of a 2-D plane (0..1).

    The estimate is the fraction of samples whose LSB carries message bits
    (bits per pixel for grayscale). Clean natural images give ~0.0-0.03.
    """
    x = plane.astype(np.int16)
    h, w = x.shape
    w4 = (w // 4) * 4
    if h == 0 or w4 == 0:
        return 0.0
    groups = x[:, :w4].reshape(-1, 4)
    rm, sm, rnm, snm = _rs_counts(groups)
    rm1, sm1, rnm1, snm1 = _rs_counts(groups ^ 1)

    d0, d1 = rm - sm, rm1 - sm1
    n0, n1 = rnm - snm, rnm1 - snm1
    a = 2.0 * (d1 + d0)
    b = n0 - n1 - d1 - 3.0 * d0
    c = d0 - n0
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return 0.0
        z = -c / b
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            return 0.0
        r = np.sqrt(disc)
        z1, z2 = (-b + r) / (2 * a), (-b - r) / (2 * a)
        z = z1 if abs(z1) < abs(z2) else z2
    if abs(z - 0.5) < 1e-12:
        return 1.0
    p = z / (z - 0.5)
    return float(np.clip(p, 0.0, 1.0))


def rs_block_map(plane: np.ndarray, block: int = 64) -> np.ndarray:
    """RS estimate on non-overlapping blocks -> coarse 'where is the payload' map."""
    h, w = plane.shape
    rows, cols = max(1, h // block), max(1, w // block)
    out = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = rs_estimate(plane[i * block:(i + 1) * block, j * block:(j + 1) * block])
    return out
