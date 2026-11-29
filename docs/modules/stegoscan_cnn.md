# Module explained: `stegoscan/cnn.py` + `scripts/train_cnn.py`, the comparison CNN

**Owner:** Muhammad Ali Mahoon · **Optional** (needs PyTorch; the scanner works without it)

## Architecture

```
input 1×H×W  (pixel − 128)
  → fixed high-pass bank: KV 5×5, EDGE 3×3, d1 h/v, d2 h/v  (6 maps, NOT trained)
  → TLU: clamp to [−3, 3]
  → [conv3×3 → BatchNorm → ReLU → avgpool/2] × 3    (16, 32, 64 ch)
  → conv3×3 → BN → ReLU (128 ch)
  → global average pool → linear(2)
```

~100k trainable parameters, so it trains on a CPU.

## Why the fixed first layer?

A CNN that starts from random filters on raw pixels learns *content* and never
converges on ±1 noise. Published steganalysis CNNs (Xu-Net, Yedroudj-Net,
SRNet) therefore start from SRM high-pass filters. The TLU (truncation)
removes large residuals, which come from edges and not from embedding.

## Training tricks

* **Pairs:** every batch contains a cover *and* its own stego version, so the
  only difference the network can use is the embedding.
* **Curriculum:** 2 epochs at 0.4 bpp, 2 at {0.2, 0.4}, then all rates. Starting
  with the easy signal helps convergence.
* Random 128×128 crops plus 90° rotations for augmentation. Evaluation runs on
  the full 256×256 image (global pooling allows any size).
* AdamW with a one-cycle LR schedule. 10 epochs ≈ 15–25 min on 4 CPU cores.

## Usage

```bash
python scripts/train_cnn.py --epochs 10                       # → models/cnn_detector.pt
python -m stegosentinel scan folder/ --cnn                    # adds CNN score to the report
```

## Results (from `results/RESULTS.md`)

| | seq/random, 0.05 bpp | seq/random, ≥ 0.2 bpp | **lsbm**, 0.05 → 0.4 bpp |
|---|---|---|---|
| CNN AUC | 0.70 / 0.79 | 0.94 – 0.99 | **0.79 → 0.99** |
| LightGBM AUC | 0.89 / 0.90 | 0.99 – 1.00 | 0.74 → 0.97 |

* On **LSB replacement** the feature model wins clearly. Its 9 LSB-aware
  scalars (RS, pair statistics) catch the replacement asymmetry directly, which
  the CNN has to discover from data.
* On **LSB matching** (the stealthiest method) the small CNN is the **best
  detector** at every rate, even though it trained for only ~19 CPU-minutes.
  Learned filters pick up ±1 noise better than our fixed 1259-dim feature set.
* Caveat: the CNN threshold is the raw 0.5 and is **not calibrated** (16 % FPR
  on clean test covers, against ~4 % for LightGBM). Its accuracy/F1 numbers are
  therefore not directly comparable. AUC is. Calibrating it the way
  `models._fpr_threshold` does is an easy next step, and so is fusing CNN +
  LightGBM scores.
