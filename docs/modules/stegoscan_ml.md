# Module explained: `stegoscan/features.py`, `models.py`, `dataset.py`, the ML detector

**Owner:** Muhammad Ali Mahoon · **Used by:** scanner, `scripts/train.py`, `scripts/evaluate.py`

## Why features and not raw pixels?

Embedding changes a pixel by at most 1. Image *content* (edges, textures)
varies by tens or hundreds. A model looking at raw pixels mostly sees content.
Steganalysis therefore first **suppresses content** with high-pass filters,
which leaves the *noise residual*, where the ±1 changes stand out.

## Feature extraction (`features.py`), "SRM-lite", 1259 values

Inspired by the Spatial Rich Model (Fridrich & Kodovský, 2012):

1. **Residuals.** Five predictors of each pixel from its neighbours:

   | name | filter | captures |
   |---|---|---|
   | `d1` | x[i+1] − x[i] (horizontal and vertical) | first-order noise |
   | `d2` | x[i−1] − 2x[i] + x[i+1] | second-order |
   | `d3` | −x[i−1] + 3x[i] − 3x[i+1] + x[i+2] | third-order |
   | `kv` | 5×5 KV kernel ÷ 12 | the standard steganalysis high-pass |
   | `edge` | 3×3 edge kernel ÷ 4 | |

2. **Quantise and truncate:** `Q = clip(round(R/q), −2, 2)` → 5 symbols, at two
   steps q (fine and coarse).
3. **Co-occurrence:** count every horizontal and vertical *triplet* of
   neighbouring symbols → 5³ = 125 bins, normalised.
   5 residuals × 2 steps × 125 = **1250** features. Embedding noise makes the
   triplets slightly more "random", which shifts mass between bins.
4. **9 LSB-aware scalars:** chi-square p (whole image and first half), RS rate,
   RS asymmetry after flipping all LSBs, histogram pair imbalance (mean and
   std), fraction of LSB = 1, LSB agreement between neighbours, overall noise
   level.

Cost: about 23 ms for a 256×256 plane.

## Dataset (`dataset.py`, `scripts/build_features.py`)

* Covers: BOSSbase 1.01 (10,000 raw-developed grayscale photos, 512×512),
  centre-cropped and resized to 256×256 (`scripts/prepare_covers.py`). We use
  the first 6,000.
* For every cover: the clean image plus 3 methods × 4 rates
  (0.05 / 0.1 / 0.2 / 0.4 bpp) = 13 rows, so 78,000 rows in total.
* Stego images come from the *real* StegoKit `embed_bits`, using uniformly
  random bits in place of AES output (ciphertext is indistinguishable from random;
  this is about 100× faster). Each image gets its own random key/permutation.
* **Split by cover**: 4,000 train / 2,000 test covers (`split_covers`, seed 0).
  A cover and all its stego versions are always in the same split, so the model
  cannot recognise image content it has seen before.

## Models (`models.py`)

* **Classifier:** LightGBM, 600 trees, 63 leaves, learning rate 0.05,
  feature/row subsampling. Clean rows are weighted so both classes count equally.
* **Rate regressor:** LightGBM regressor on the same features, predicting bpp
  (0 for clean). Used for "estimated payload size".
* **Threshold:** chosen on a 15 % validation split of the *training* covers so
  that only 5 % of clean validation images are flagged (`_fpr_threshold`).
  A scanner that raises too many false alarms gets ignored.
* **Two variants** (`scripts/train.py`):
  `lgbm_detector.joblib` (trained on all 3 methods) and
  `lgbm_lsb_only.joblib` (trained on seq + random only, for the generalisation test).

## Explanations

`Detector.explain` uses LightGBM's built-in TreeSHAP (`pred_contrib=True`). This
gives exact SHAP values per feature, with no `shap` package needed at scan time.
They are summed per feature group (e.g. `kv_q1`) and mapped to plain-English
descriptions, which appear in the report and the GUI as "top evidence".

## How to retrain

```bash
python scripts/build_features.py --covers data/covers --n 6000
python scripts/train.py
python scripts/evaluate.py
```
