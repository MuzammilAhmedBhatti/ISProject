"""LightGBM steganalysis detector: a classifier (stego vs clean) plus a
regressor that estimates the embedding rate, saved together as one bundle.

Explanations use LightGBM's built-in TreeSHAP (``pred_contrib=True``), which
gives exact SHAP values per feature without needing the ``shap`` package at
scan time. Contributions are summed per feature group (e.g. ``kv_q1`` = the
co-occurrences of the KV-filter residual at quantisation step 1).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from .features import feature_groups, feature_names

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "lgbm_detector.joblib"

GROUP_DESCRIPTIONS = {
    "d1_q1": "1st-order pixel differences (fine)",
    "d1_q2": "1st-order pixel differences (coarse)",
    "d2_q1": "2nd-order residual (fine)",
    "d2_q2": "2nd-order residual (coarse)",
    "d3_q1": "3rd-order residual (fine)",
    "d3_q3": "3rd-order residual (coarse)",
    "kv_q1": "KV 5x5 noise residual (fine)",
    "kv_q2": "KV 5x5 noise residual (coarse)",
    "edge_q1": "3x3 edge residual (fine)",
    "edge_q2": "3x3 edge residual (coarse)",
    "chi_p": "chi-square pairs-of-values test",
    "chi_p_half": "chi-square test on first half of image",
    "rs_rate": "RS-analysis rate estimate",
    "rs_rate_lsbflip_gap": "RS asymmetry after LSB flip",
    "pair_diff_mean": "histogram pair imbalance (mean)",
    "pair_diff_std": "histogram pair imbalance (spread)",
    "lsb_ones_frac": "fraction of 1s in LSB plane",
    "lsb_hneighbour_agree": "LSB agreement of neighbours",
    "noise_std_kv": "overall noise level",
}


def _lgbm_params(seed: int = 0) -> dict:
    return dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                min_child_samples=20, reg_lambda=1.0, random_state=seed,
                n_jobs=-1, verbose=-1)


@dataclass
class Detector:
    clf: object
    reg: object | None
    threshold: float = 0.5
    trained_on: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray, rate: np.ndarray | None = None,
              sample_weight: np.ndarray | None = None, trained_on=(), seed: int = 0,
              X_val=None, y_val=None, target_fpr: float = 0.05) -> "Detector":
        from lightgbm import LGBMClassifier, LGBMRegressor

        clf = LGBMClassifier(**_lgbm_params(seed))
        clf.fit(X, y, sample_weight=sample_weight)
        reg = None
        if rate is not None:
            reg = LGBMRegressor(**{**_lgbm_params(seed), "n_estimators": 400})
            reg.fit(X, rate)
        det = cls(clf, reg, 0.5, list(trained_on))
        if X_val is not None:
            det.threshold = det._fpr_threshold(X_val, y_val, target_fpr)
            det.metadata["target_fpr"] = target_fpr
            # Lower "SUSPICIOUS" band: twice the false-alarm budget of the STEGO verdict.
            det.metadata["suspicious_threshold"] = det._fpr_threshold(X_val, y_val, 2 * target_fpr)
        return det

    def _fpr_threshold(self, X, y, target_fpr: float) -> float:
        """Lowest threshold whose false-positive rate on held-out clean images <= target.

        A scanner that flags 1 in 8 clean photos is useless in practice, so we
        fix the false-alarm budget (default 5 %) and take whatever detection
        rate that leaves, instead of maximising balanced accuracy.
        """
        p_clean = np.sort(self.predict_proba(X[y == 0]))
        k = int(np.ceil((1 - target_fpr) * len(p_clean))) - 1
        return float(np.clip(p_clean[max(0, k)] + 1e-6, 0.05, 0.999))

    # ---------------------------------------------------------------- predict
    @property
    def suspicious_threshold(self) -> float:
        return float(self.metadata.get("suspicious_threshold", 0.95 * self.threshold))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(np.atleast_2d(X))[:, 1]

    def predict_rate(self, X: np.ndarray) -> np.ndarray:
        if self.reg is None:
            return np.full(len(np.atleast_2d(X)), np.nan)
        return np.clip(self.reg.predict(np.atleast_2d(X)), 0.0, 1.0)

    def explain(self, x: np.ndarray, top: int = 5) -> list[dict]:
        """Top feature groups pushing this image towards 'stego' (TreeSHAP)."""
        contrib = self.clf.booster_.predict(np.atleast_2d(x), pred_contrib=True)[0][:-1]
        groups = feature_groups()
        names = feature_names()
        agg: dict[str, float] = {}
        for n, c in zip(names, contrib):
            g = groups[n]
            agg[g] = agg.get(g, 0.0) + float(c)
        ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:top]
        return [{"group": g, "description": GROUP_DESCRIPTIONS.get(g, g),
                 "contribution": round(v, 4)} for g, v in ranked]

    # ------------------------------------------------------------------- io
    def save(self, path: str | Path = DEFAULT_MODEL) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "reg": self.reg, "threshold": self.threshold,
                     "trained_on": self.trained_on, "metadata": self.metadata,
                     "n_features": len(feature_names())}, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> "Detector":
        # The bundle wraps LightGBM boosters in scikit-learn classes. Loading it with an
        # older scikit-learn (e.g. 1.7 on Python 3.10) warns, but the predictions were
        # verified identical (see models/README.md), so that specific warning is muted.
        with warnings.catch_warnings():
            try:
                from sklearn.exceptions import InconsistentVersionWarning
                warnings.simplefilter("ignore", InconsistentVersionWarning)
            except ImportError:
                pass
            b = joblib.load(path)
        if b.get("n_features") != len(feature_names()):
            raise ValueError("model was trained with a different feature set; retrain it")
        return cls(b["clf"], b["reg"], b["threshold"], b["trained_on"], b.get("metadata", {}))
