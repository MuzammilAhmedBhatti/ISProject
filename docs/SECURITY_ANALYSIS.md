# Security analysis: findings, results, limitations and lessons

All numbers come from `scripts/evaluate.py` (full tables:
[`results/RESULTS.md`](../results/RESULTS.md), raw: `results/metrics.json`).

## 1. Experimental setup

| item | value |
|---|---|
| covers | BOSSbase 1.01, first 6,000 images, centre-cropped and resized 512→256, grayscale |
| split | by cover: 4,000 train (of which 15 % validation for the threshold) / 2,000 test |
| stego variants | 3 methods × {0.05, 0.1, 0.2, 0.4} bpp per cover, made with StegoKit's embedding code |
| test condition | balanced: 2,000 clean test covers vs their 2,000 stego versions at one method/rate |
| metrics | accuracy, precision, recall, F1 at each detector's operating threshold; ROC-AUC (threshold-free) |
| operating point | LightGBM threshold set for 5 % FPR on validation covers; RS 0.15; chi-square p 0.99; CNN 0.5 |

For scale: 0.05 bpp in a 256×256 gray image ≈ 410 bytes, and 0.4 bpp ≈ 3.3 KB.

## 2. Results

### ROC-AUC (0.5 = guessing, 1.0 = perfect)

| condition | LightGBM (all) | LightGBM (no LSBM) | chi-square | RS | **StegoScan** | CNN |
|---|---|---|---|---|---|---|
| seq @ 0.05 | 0.892 | 0.923 | 0.538 | 0.853 | **0.890** | 0.702 |
| seq @ 0.1 | 0.971 | 0.981 | 0.568 | 0.943 | **0.970** | 0.848 |
| seq @ 0.4 | 0.999 | 0.999 | 0.725 | 0.993 | **0.999** | 0.975 |
| random @ 0.05 | 0.902 | 0.906 | 0.521 | 0.834 | **0.899** | 0.793 |
| random @ 0.1 | 0.982 | 0.982 | 0.543 | 0.942 | **0.980** | 0.909 |
| random @ 0.4 | 0.999 | 1.000 | 0.696 | 0.998 | **1.000** | 0.987 |
| lsbm @ 0.05 | 0.738 | 0.575 | 0.507 | 0.514 | **0.737** | 0.794 |
| lsbm @ 0.1 | 0.863 | 0.620 | 0.513 | 0.520 | **0.861** | 0.908 |
| lsbm @ 0.2 | 0.939 | 0.670 | 0.528 | 0.522 | **0.936** | 0.970 |
| lsbm @ 0.4 | 0.974 | 0.722 | 0.559 | 0.528 | **0.972** | 0.988 |

### StegoScan at its operating point (FPR on clean test covers = 4.4 %)

| | 0.05 bpp | 0.1 bpp | 0.2 bpp | 0.4 bpp |
|---|---|---|---|---|
| recall, seq | 0.52 | 0.85 | 0.96 | 1.00 |
| recall, random | 0.51 | 0.90 | 0.98 | 1.00 |
| recall, lsbm | 0.11 | 0.33 | 0.64 | 0.83 |
| precision (all) | 0.71 – 0.92 | 0.88 – 0.95 | 0.94 – 0.96 | 0.95 – 0.96 |

* The 5 % FPR target picked on validation held on unseen test covers (4.0 %
  for LightGBM alone). The calibration transfers.
* Rate estimate (LightGBM regressor): mean absolute error 0.02–0.05 bpp
  (0.08 for LSBM at 0.4 bpp).
* Speed: **61 ms per 256×256 image** for the full pipeline in one process
  (hash + classical tests + features + model). Folder scans run in parallel.

![AUC vs payload](../results/figures/auc_vs_rate.png)

## 3. Findings

### F1. LSB replacement is broken at almost any useful payload

RS analysis alone reaches AUC 0.94 at 0.1 bpp and ≥ 0.985 at 0.2 bpp for both
sequential and random LSB replacement. It needs no training and estimates the
rate. Randomising positions with a key does **not** help against RS, because RS
measures a global statistical asymmetry, not a location. The only thing
key-seeded positions defeat is the sequential-prefix analysis.

### F2. LSB matching defeats every classical test

Chi-square and RS fall to AUC ≈ 0.51–0.56 on LSBM at every rate. This is
exactly what theory predicts: ±1 at random removes the pair asymmetry both
tests rely on. Only learned detectors still work (LightGBM 0.97, CNN 0.99 at
0.4 bpp). Even they need ≥ 0.2 bpp for reliable detection at a 5 % false-alarm
budget (recall 0.64 at 0.2 bpp, 0.11 at 0.05 bpp).

### F3. Detectors do not generalise to unseen techniques: the key experiment

| LSBM payload | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| AUC, trained **with** LSBM | 0.738 | 0.863 | 0.939 | 0.974 |
| AUC, trained **without** LSBM | 0.575 | 0.620 | 0.670 | 0.722 |
| accuracy, without LSBM | 0.513 | 0.535 | 0.562 | 0.590 |

The model trained only on LSB replacement is as good as or slightly *better* on
the methods it saw (it specialises), but on LSB matching its accuracy is close
to a coin flip, even at 0.4 bpp. It learned "the replacement fingerprint",
not "embedding noise". **Defensive lesson:** a steganalysis model is only as
good as the techniques in its training set. Detectors need retraining as
attackers change methods, and mixing methods during training costs almost
nothing on the old ones.

![Generalisation](../results/figures/generalisation.png)

### F4. Chi-square is not a usable detector on modern photos

On resized BOSSbase images many *clean* covers already have smooth,
"equalised-looking" histograms (90th percentile p = 0.62 on clean training
covers). With a 0.99 threshold its FPR is 4 % but its AUC is ≤ 0.73 even at
0.4 bpp. In an earlier version where it could vote (prefix-scan rule) it caused
**33 % false positives**. It now only provides evidence text and the
sequential-length estimate.

### F5. Hand-crafted features vs CNN

LightGBM on 1259 features wins on LSB replacement (it is given RS and pair
statistics directly). The tiny CNN (≈100k parameters, 19 CPU-minutes) wins on
LSB matching. In a production system the best option would be to fuse both
scores, with the CNN calibrated to the same FPR target.

### F6. Operating point matters as much as the model

With the threshold chosen to maximise balanced accuracy, the same LightGBM
model flagged **12 %** of clean photos. Choosing it for a 5 % FPR budget cut
false alarms by 3× and lowered recall only at the smallest payloads. For
a DLP/forensic triage tool, false-alarm rate is the number users notice.

## 4. Threat model and security of StegoKit

| asset / property | mechanism | holds against |
|---|---|---|
| payload confidentiality | AES-256-GCM, key via Argon2id (64 MiB) with random salt | anyone without the passphrase |
| payload integrity | GCM tag, header as associated data | pixel modification, header tampering, truncation |
| positions secrecy | PBKDF2-seeded permutation (`random`, `lsbm`) | extraction without the key |
| undetectability | LSB matching at low rate | classical tests only (see F2); **not** a trained detector at ≥ 0.2 bpp |

Known weaknesses (by design or scope):

* **Detectability is the real weak point.** Encryption protects *content*, not
  the *fact* of communication. At ≥ 0.2 bpp even LSBM is caught 64–83 % of the
  time at a 5 % false-alarm rate.
* The position seed uses a fixed application salt (needed so the extractor can
  find positions). The 32-bit length header sits in those positions. This
  reveals nothing without the passphrase, but equal passphrases mean equal
  position orders across images.
* No resistance to active wardens: re-compressing, resizing or even
  re-quantising the image destroys the payload (GCM then reports failure,
  rather than returning corrupted data).
* No adaptive embedding (e.g. HUGO/WOW/S-UNIWARD put changes in textured areas).
  Those would lower detection further and are the natural next attack-side step.

## 5. Limitations of the evaluation

* One cover source (BOSSbase, grayscale, resized). Real-world photos
  (JPEG-origin, phone pipelines, colour) shift the clean distribution: expect
  more false positives until the model is retrained on similar images. This is
  the well-known *cover-source mismatch* problem.
* The ML model was trained on grayscale planes. RGB images are scored per
  channel, which is reasonable but not trained for colour correlations.
* Stego training data uses random bits instead of AES output (statistically
  equivalent), with one payload rate per variant and rates fixed to 4 levels.
* The CNN is small and trained briefly. Its threshold is uncalibrated.
* JPEG/DCT-domain steganography, audio/video carriers and network monitoring
  are out of scope (as in the proposal).

## 6. Lessons learned

1. **Encrypt-then-hide is necessary but not sufficient.** It hides content, not
   existence.
2. **The embedding operation matters more than position secrecy.** Replacing
   with ±1 matching did more for stealth than any key-based scattering.
3. **Small payloads are the attacker's best friend.** Every detector degrades
   sharply below 0.1 bpp.
4. **Evaluate on the technique you did not train on.** Our in-distribution
   numbers (AUC ≈ 1.0) would have hidden a near-total failure on LSBM.
5. **Calibrate with clean data you did not train on.** Both the chi-square
   rule and the first ML threshold looked fine until we measured FPR on clean
   held-out covers.
6. **Engineering details matter in security tooling:** a fork-after-OpenMP
   deadlock silently hung the folder scanner. A forensic tool also needs
   hashes, integrity checks and reproducible reports, not just a model.
