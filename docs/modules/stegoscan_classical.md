# Module explained: `stegoscan/classical.py`, chi-square attack and RS analysis

**Owner:** Muzammil Ahmed Bhatti · **Used by:** scanner, features, evaluation

Both tests are classic, non-ML steganalysis. They need no training and are
fully explainable, but they only target LSB **replacement**.

## 1. Chi-square (pairs-of-values) attack (Westfeld & Pfitzmann, 1999)

**Observation.** LSB replacement with random (encrypted) bits moves values
between 2k and 2k+1 only. After heavy embedding, `count(2k) ≈ count(2k+1)` for
every k.

**Test.** For each pair, the expected count under "embedded" is
`(n_2k + n_2k+1)/2`. Compute
`χ² = Σ (n_2k − expected)² / expected` and the p-value with k−1 degrees of
freedom. A **high p** means the histogram fits the embedded model, so the image
is suspicious.

**Implementation note.** The 100 prefix histograms are built in a single
pass (each chunk's histogram is added to a running total), so the scan is
O(n) instead of O(100·n): 7 s → under 1 s on a 12-megapixel image, with
bit-identical results.

**Prefix scan.** Running the test on the first 1 %, 2 %, … 100 % of samples
gives a curve. For sequential embedding it stays high and then drops where the
message ends, which gives a length estimate (`seq_length_estimate`). The
cumulative curve tends to *overshoot* (later prefixes still contain the
payload), so read the estimate as an upper bound.

**What we found.** On downsampled BOSSbase photos the test is unreliable on its
own. Measured on 1,200 *clean training* covers:

| quantile | whole-image p (clean) |
|---|---|
| 90 % | 0.62 |
| 95 % | 0.96 |
| 99 % | 0.9994 |

Smooth histograms (resampled, low-noise images) already look "equalised". A
decision rule on chi-square gave a false-positive rate of **0.33**, so in the
scanner it only produces *evidence text* and the sequential-length estimate.
It does not vote. It is still one of the ML features.

## 2. RS analysis (Fridrich, Goljan & Du, 2001)

**Observation.** Natural images are locally smooth. Flipping LSBs usually makes
a small pixel group *less* smooth. LSB replacement disturbs a known
relationship between two flipping operations:

* F₁: 0↔1, 2↔3, … (what LSB replacement does)
* F₋₁: −1↔0, 1↔2, … (the "shifted" flip)

**Procedure.** Split the image into groups of 4 horizontal pixels and measure
smoothness `f = Σ|xᵢ₊₁ − xᵢ|`. Apply mask [0,1,1,0] with F₁ and with F₋₁, and
count the **R**egular groups (f increased) and the **S**ingular ones (f
decreased): R_M, S_M, R_−M, S_−M. Repeat on the image with *all* LSBs flipped.
These four differences fit a quadratic whose root z gives the estimated
embedding rate `p = z / (z − ½)`.

**Saturation fallback (bug found in testing).** Near 100 % embedding the
quadratic degenerates (a, b → 0) and returns 0, which is wrong exactly where the
payload is densest: a fully embedded image, or the top blocks of a sequential
payload in the block map. The tell-tale is that R_M − S_M (d0) collapses to 0
while R₋M − S₋M (n0) stays large; clean images have d0 ≈ n0. If the quadratic
returns ≤ 0.05 but d0/n0 < 0.2 (with n0 ≥ 0.1), we return 1 − d0/n0.
Calibration on 1,500 clean *training* covers: 0 triggers on whole images, 0.1 %
on 64×64 blocks. It rescues 31–47 % of the 0.9–1.0 bpp images the quadratic
missed. The ML features keep the plain quadratic
(`saturation_fallback=False`), so the trained models see exactly the features
they were trained on.

**What we found.** RS works very well on LSB replacement (AUC ≈ 0.99 at
≥ 0.2 bpp, for both seq and random) and estimates the rate within a few
hundredths. On LSB matching it is no better than guessing (AUC ≈ 0.52), as the
theory predicts. Clean covers: 95th percentile 0.09, 99th percentile 0.26.

**In the scanner.** RS > 0.15 → evidence text. RS > 0.25 (≈ 1 % FPR on
training covers) → the image is flagged on its own (`RS_OVERRIDE`).
`rs_block_map` runs RS on 64×64 blocks (32×32 is too noisy) to show *where* in the image the
payload sits (GUI heat map).

## Tests

`tests/test_stegoscan.py`: chi-square flags full-rate replacement; the prefix
scan finds a sequential payload; RS estimates a 0.4 bpp random payload in
[0.25, 0.55].
