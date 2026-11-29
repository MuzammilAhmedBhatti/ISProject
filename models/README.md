# Trained models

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
