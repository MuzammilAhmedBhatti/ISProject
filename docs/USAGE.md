# Usage guide

## 1. Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Minimal install (hide/reveal + LightGBM scan only):
`pip install numpy pillow cryptography argon2-cffi scipy scikit-learn lightgbm joblib`.
CPU-only PyTorch for the CNN:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Optionally install as a package: `pip install -e .`, which gives you the
`stegosentinel` command in place of `python -m stegosentinel`.

Check that it works: `python -m pytest -q` (43 tests).

## 2. StegoKit (hide / reveal)

### `capacity`

```bash
python -m stegosentinel capacity --cover samples/covers/boss_00011.png
```

Prints the maximum payload and the payload at 0.05–0.4 bits per sample. Lower
rates are harder to detect (see `results/RESULTS.md`).

### `hide`

```bash
python -m stegosentinel hide --cover photo.png --file secret.pdf --out stego.png \
       [--method lsbm|random|seq] [--kdf argon2|pbkdf2] [--passphrase ...]
python -m stegosentinel hide --cover photo.png --text "meet at 9" --out stego.png
```

| option | default | meaning |
|---|---|---|
| `--method` | `lsbm` | `seq` sequential LSB, `random` key-seeded LSB, `lsbm` LSB matching (most stealthy) |
| `--kdf` | `argon2` | key derivation: Argon2id or PBKDF2-SHA256 (600k iterations) |
| `--passphrase` | prompt | also read from `STEGO_PASSPHRASE`. The prompt is preferred (keeps it out of shell history) |

The output must be `.png`, `.bmp`, `.tif` or `.pgm`. JPEG input is accepted as
a *cover* (it is decoded to pixels), but output is always lossless.

### `reveal`

```bash
python -m stegosentinel reveal --image stego.png --out-dir recovered/ [--method ...]
```

Restores the original file name. Exit code 2 if the passphrase is wrong, the
image holds nothing, or the image was modified (the GCM tag check fails).

## 3. StegoScan

```bash
python -m stegosentinel scan <image-or-folder> [options]
```

| option | meaning |
|---|---|
| `--quarantine DIR` | copy STEGO images into DIR (with a SHA-256 integrity check) |
| `--move` | move instead of copy |
| `--include-suspicious` | also quarantine SUSPICIOUS images |
| `--report-dir DIR` | where JSON/HTML reports go (default `reports/`) |
| `--no-report` | skip writing reports |
| `--threshold T` | override the model threshold (lower = more sensitive, more false alarms) |
| `--trust-ml` | let the ML model vote on **colour** images too. By default colour images are judged by RS analysis only, because the grayscale-trained model false-alarms on real colour photos (see `results/REALPHOTOS.md`) |
| `--cnn` | also run the CNN (needs torch and `models/cnn_detector.pt`) |
| `--model PATH` | other LightGBM bundle, e.g. `models/lgbm_lsb_only.joblib` |
| `--workers N` | parallel processes for folders |
| `--json` | print full results as JSON |

Output per image: verdict, score, estimated rate, the reasons, and
`[rs-only (out of domain)]` when a colour image was judged by RS alone. Exit
code 1 if anything is STEGO. Large images (e.g. 12 MP photos) are scored on a
grid of 256×256 tiles: about 4 s per image.

## 4. Reproducing the experiments

```bash
# 1. data (1.6 GB download)
curl -LO https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
unzip -q BOSSbase_1.01.zip
python scripts/prepare_covers.py --src BOSSbase_1.01 --out data/covers          # ~1 min

# 2. features for 6000 covers × 13 versions                                     # ~7 min
python scripts/build_features.py --covers data/covers --n 6000 --out data/features.npz

# 3. models
python scripts/train.py                                                         # ~2 min
python scripts/train_cnn.py --epochs 10                                         # ~15-25 min, optional

# 4. evaluation → results/RESULTS.md, results/metrics.json, results/figures/
python scripts/evaluate.py            # add --no-cnn to skip the CNN
python scripts/evaluate_realphotos.py # real colour photos (downloads Kodak, ~15 MB), ~6 min
```

Times are for 4 CPU cores. Do not run two trainings at once, because they
fight over the cores.

Any folder of your own photos also works as covers with `prepare_covers.py`.
Results will differ from BOSSbase, especially for JPEG-origin photos.

## 5. GUI

```bash
streamlit run app/streamlit_app.py
```

Opens http://localhost:8501 with Hide / Reveal / Scan tabs.

## 6. Troubleshooting

| symptom | cause / fix |
|---|---|
| `refusing to save stego image as '.jpg'` | use `.png` |
| `payload needs N bits but the image only has M` | bigger cover, smaller file, or compress it first |
| reveal fails with the right passphrase | the image was re-saved, resized or sent through a service that re-compresses it (WhatsApp, Facebook, …) |
| `warning: no ML model found` | run `scripts/train.py`, or check that `models/lgbm_detector.joblib` exists |
| many clean *grayscale* photos flagged | they differ from the training data (JPEG-origin, heavy denoising, synthetic). Raise `--threshold` or retrain on similar images |
| colour photo shows "ML not used" | intended: the domain guard judges colour images by RS only (see `docs/modules/scanner_and_report.md`) |
| `scan --cnn` warns "needs PyTorch" | the scan continues without the CNN. Install torch to use it |
| `the CNN detector needs PyTorch` | install torch (see §1) or drop `--cnn` |
