# StegoSentinel

**Encrypted image steganography with an ML steganalysis detector**:
a red-team vs blue-team covert-channel project for CS3002 Information Security, Fall 2026.

| | |
|---|---|
| **Team** | Mohammad Ibrahim Salman (23L-0723) · Muzammil Ahmed Bhatti (23L-0688) · Muhammad Ali Mahoon (23L-0531) |
| **Topics** | Steganography · Forensic analysis · Machine learning · Data-exfiltration detection |
| **Language** | Python 3.10+ (NumPy, Pillow, cryptography, LightGBM, PyTorch, Streamlit) |

```
 ┌──────────── StegoKit (attack) ────────────┐        ┌──────────── StegoScan (defence) ─────────────┐
 secret file → zlib → AES-256-GCM → LSB embed → stego.png → chi² · RS · LightGBM · CNN → verdict + report
              (Argon2id key)    seq | random | lsbm         ↑                              │
                                                            └── labelled training data ────┘
```

* **StegoKit** hides any file inside a PNG/BMP. The payload is compressed and
  encrypted with AES-256-GCM (key from Argon2id or PBKDF2), then written into
  pixel LSBs with one of three methods of increasing stealth: **sequential
  LSB**, **key-seeded random LSB**, **LSB matching (±1)**. A wrong passphrase or
  a single modified pixel is detected by the GCM tag.
* **StegoScan** gives every image a probability of carrying hidden data using
  the classical **chi-square attack** and **RS analysis**, plus a **LightGBM**
  model on 1259 SRM-style residual features and a small **CNN** for comparison.
  It estimates the embedding rate, explains its decision (TreeSHAP), scans
  folders, **quarantines** flagged files and writes a **forensic HTML/JSON report**.

## Headline results

Test set: 2,000 held-out BOSSbase 1.01 covers (256×256), each with 12 stego
versions. ROC-AUC (higher is better, 0.5 = guessing). Full tables in
[`results/RESULTS.md`](results/RESULTS.md), discussion in
[`docs/SECURITY_ANALYSIS.md`](docs/SECURITY_ANALYSIS.md).

| payload (bpp) | seq | random | **lsbm** | lsbm, model trained *without* lsbm |
|---|---|---|---|---|
| 0.05 | 0.890 | 0.899 | 0.737 | 0.575 |
| 0.1  | 0.970 | 0.980 | 0.861 | 0.620 |
| 0.2  | 0.993 | 0.997 | 0.936 | 0.670 |
| 0.4  | 0.999 | 1.000 | 0.972 | 0.722 |

StegoScan (combined) AUC; false-positive rate on clean test images **4.4 %**; **53 ms** per image.

* **LSB replacement is caught almost perfectly**, even by classical RS analysis (no ML needed).
* **LSB matching beats chi-square and RS completely** (AUC ≈ 0.5). Only trained detectors see it.
  The small CNN is the best LSBM detector (AUC 0.79 → 0.99).
* **A detector that never saw LSB matching barely beats a coin flip on it**: the key red-vs-blue lesson.
* **On real colour photos the ML model breaks** (it flagged 21/24 clean Kodak photos) while RS analysis
  stays reliable. StegoScan therefore judges colour images by RS only: 4 % false alarms, 96–100 % of
  LSB replacement at 0.2 bpp caught ([`results/REALPHOTOS.md`](results/REALPHOTOS.md)).

## Quick start

```bash
git clone <this repo> && cd ISProject
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # torch/streamlit are optional
python -m pytest -q                                     # 43 tests, ~10 s
```

### Hide and reveal (CLI)

```bash
python -m stegosentinel capacity --cover samples/covers/boss_00011.png
python -m stegosentinel hide   --cover samples/covers/boss_00011.png --file secret.txt --out stego.png --method lsbm
python -m stegosentinel reveal --image stego.png --out-dir recovered/
```

The passphrase is prompted for (or read from `--passphrase` / `STEGO_PASSPHRASE`).
Output must be lossless (`.png`, `.bmp`, `.tif`): JPEG would destroy the payload.

### Scan (CLI)

```bash
python -m stegosentinel scan suspicious_folder/ --quarantine quarantine/ --report-dir reports/
python -m stegosentinel scan one_image.png --json
```

Exit code `1` if anything was flagged as STEGO (handy in scripts and CI).

### GUI

```bash
streamlit run app/streamlit_app.py
```

Tabs: **Hide** (shows the changed-pixel map), **Reveal**, **Scan** (verdict,
scores, block-level RS map, top ML evidence).

### Reproduce the experiments (≈25 min on 4 CPU cores)

```bash
curl -LO https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip && unzip BOSSbase_1.01.zip
python scripts/prepare_covers.py --src BOSSbase_1.01 --out data/covers
python scripts/build_features.py --covers data/covers --n 6000      # 78k feature rows
python scripts/train.py                                             # 2 LightGBM models
python scripts/train_cnn.py --epochs 10                             # optional CNN
python scripts/evaluate.py                                          # results/ tables + figures
python scripts/evaluate_realphotos.py                               # real colour photos (Kodak)
```

## Documentation

| document | contents |
|---|---|
| [`docs/USAGE.md`](docs/USAGE.md) | installation, every CLI option, GUI, pipeline, troubleshooting |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | components, data flow, file formats, design decisions |
| [`docs/SECURITY_ANALYSIS.md`](docs/SECURITY_ANALYSIS.md) | results, findings, threat model, limitations, lessons |
| [`docs/modules/`](docs/modules/) | plain-language explanation of every module: crypto, embedding, chi-square/RS, features/ML, CNN, scanner |
| [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) | step-by-step live demo for the in-class evaluation |
| [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md) | contribution statement of each member |
| [`CLAUDE.md`](CLAUDE.md) | repository map, invariants and conventions (start here when changing code) |

## Project layout

```
stegosentinel/   package: crypto, imageio, cli, stegokit/, stegoscan/
app/             Streamlit GUI
scripts/         dataset → features → training → evaluation
models/          trained LightGBM (+ CNN) models
results/         generated metrics, tables and figures
samples/covers/  12 test-split BOSSbase images for demos/tests
tests/           pytest suite
docs/            documentation
```

## Ethics

All payloads used are harmless text/random data we created. No real malware or
third-party data is used. BOSSbase 1.01 is a public research image database.
StegoKit is for education and for generating training data for the detector.
