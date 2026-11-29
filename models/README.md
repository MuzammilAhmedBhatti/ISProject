# Trained models

| file | trained on | used for |
|---|---|---|
| `lgbm_detector.joblib` | cover + seq + random + lsbm, rates 0.05-0.4 bpp | default StegoScan detector |
| `lgbm_lsb_only.joblib` | cover + seq + random (no LSB matching) | generalisation experiment |
| `cnn_detector.pt` | cover + all 3 methods (on-the-fly pairs) | CNN comparison (`--cnn`) |

Training data: BOSSbase 1.01 covers resized to 256x256 grayscale, train split
of `scripts/build_features.py`. Regenerate with `scripts/train.py` and
`scripts/train_cnn.py`. See `docs/modules/stegoscan_ml.md`.
