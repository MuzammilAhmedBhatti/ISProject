"""Train the LightGBM detectors from data/features.npz.

Two models are trained (same hyper-parameters, different training data):

* ``models/lgbm_detector.joblib``  - trained on all 3 methods (shipped default)
* ``models/lgbm_lsb_only.joblib``  - trained on seq + random LSB only, used for
  the generalisation experiment (tested on LSB matching it has never seen)

Usage:
    python scripts/train.py --features data/features.npz
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.stegoscan.models import Detector  # noqa: E402


def train_one(d, methods, out, val_frac=0.15, seed=0):
    train = d["split"] == "train"
    keep = train & np.isin(d["method"], ["cover", *methods])
    covers = np.unique(d["cover_id"][keep])
    rng = np.random.default_rng(seed)
    val_covers = rng.choice(covers, size=int(val_frac * len(covers)), replace=False)
    is_val = np.isin(d["cover_id"], val_covers)
    fit, val = keep & ~is_val, keep & is_val

    y = d["y"].astype(int)
    n_variants = (fit & (y == 1)).sum() / max(1, (fit & (y == 0)).sum())
    w = np.where(y[fit] == 0, n_variants, 1.0)        # balance clean vs stego
    t0 = time.time()
    det = Detector.train(d["X"][fit], y[fit], d["rate"][fit], sample_weight=w,
                         trained_on=list(methods), seed=seed,
                         X_val=d["X"][val], y_val=y[val])
    det.metadata |= {"train_rows": int(fit.sum()), "val_rows": int(val.sum()),
                    "train_seconds": round(time.time() - t0, 1), "methods": list(methods)}
    det.save(out)
    print(f"{out}: methods={methods} rows={fit.sum()} threshold={det.threshold:.2f} "
          f"({det.metadata['train_seconds']}s)")
    return det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    d = dict(np.load(a.features))
    m = Path(a.models)
    train_one(d, ("seq", "random", "lsbm"), m / "lgbm_detector.joblib")
    train_one(d, ("seq", "random"), m / "lgbm_lsb_only.joblib")
    (m / "README.md").write_text(MODELS_README)


MODELS_README = """# Trained models

| file | trained on | used for |
|---|---|---|
| `lgbm_detector.joblib` | cover + seq + random + lsbm, rates 0.05-0.4 bpp | default StegoScan detector |
| `lgbm_lsb_only.joblib` | cover + seq + random (no LSB matching) | generalisation experiment |
| `cnn_detector.pt` | cover + all 3 methods (on-the-fly pairs) | CNN comparison (`--cnn`) |

Training data: BOSSbase 1.01 covers resized to 256x256 grayscale, train split
of `scripts/build_features.py`. Regenerate with `scripts/train.py` and
`scripts/train_cnn.py`. See `docs/modules/stegoscan_ml.md`.

Saved with scikit-learn 1.9.1 and LightGBM 4.7.0 (Python 3.13). Loading was
verified to give identical scores with scikit-learn 1.7.2 on Python 3.10 and
3.11. The scikit-learn version warning is muted on load for that reason. If
LightGBM's major version changes, retrain with `scripts/train.py`.
"""

if __name__ == "__main__":
    main()
