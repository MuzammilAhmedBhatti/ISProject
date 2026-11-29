# Module explained: `stegoscan/scanner.py` + `report.py`, the StegoScan product

**Owner:** all members · **Used by:** CLI `scan`, GUI Scan tab

## Per-image pipeline (`StegoScanner.scan_image`)

```
file ──► SHA-256 (evidence hash)
     ──► load raw planes (gray: 1, RGB: 3; never converted to gray: that would average LSBs away)
     ──► chi-square prefix scan on the raster stream ─┐
     ──► RS analysis per plane ───────────────────────┤─► evidence text + rate estimate
     ──► SRM-lite features per plane ─► LightGBM ─────┤─► p(stego) = max over planes
     │                                  + regressor   │   est. rate, TreeSHAP top evidence
     └─► (optional) CNN per plane ────────────────────┘
score = max(ML probability, RS override)
verdict:  score ≥ t → STEGO   ·   score ≥ s → SUSPICIOUS   ·   else CLEAN
```

`t` is the model threshold (5 % FPR on validation) and `s` the suspicious
threshold (10 % FPR on validation). Both are stored in the model bundle.
`--threshold` overrides `t`, and `s` moves with it.

An earlier version used `s = 0.6 t`, an uncalibrated guess. Measured on clean
test covers it labelled 34 % of them SUSPICIOUS or worse, so it was replaced.

### Domain guard: colour images are judged by RS only

The ML models were trained on **grayscale** BOSSbase photos. Tested on 24 real
colour photos (Kodak set), the LightGBM model flagged **21 of 24 clean photos**.
This is cover-source mismatch: film grain and colour processing look like
"embedding noise" to a model that never saw them. RS analysis, which measures a
property of LSB replacement itself, stayed reliable on the same photos.

So for colour images (`in_domain = False`):

* the verdict comes from **RS only**, mapped onto the same score scale
  (RS 0.10 → suspicious threshold, RS 0.15 → STEGO threshold, RS 0.40 → 1.0);
* the ML/CNN scores are still computed and shown, marked *not used*;
* `decision_basis` in the JSON/HTML says `rs-only (out of domain)`;
* `--trust-ml` (CLI) / `StegoScanner(trust_ml=True)` restores ML voting.

Stated plainly: **LSB matching in colour photos is not detected** by the default
decision, because none of our detectors is calibrated for it. Measured numbers:
`results/REALPHOTOS.md`.

### Large images: tile grid

Whole-plane features on a 12-megapixel photo take ~10 s per colour plane.
Planes larger than 512×512 are scored on a 4×4 grid of 256×256 tiles (the
training size), with the first row at the top edge. Plane score =
max(mean of all tiles, mean of the top-row tiles): averaging keeps the
false-alarm rate near the calibrated value, and the top-row mean catches a
sequential payload that only covers the start of the image. RS and chi-square
still run on the full image. A 12 MP scan went from 45 s to about 4 s.

### Decision rules and their calibration

| rule | threshold | origin |
|---|---|---|
| ML p(stego) | ≈ model's `threshold` | 5 % FPR on validation covers |
| RS override | RS rate > 0.25 | 99th percentile of clean training covers |
| RS evidence | RS rate > 0.15 | text only |
| chi-square evidence | p > 0.99 | text only (too many false positives to vote) |
| sequential evidence | prefix run ≥ 5 % *and* first prefix p > 0.99 | text only |
| SUSPICIOUS band | ≈ model's `suspicious_threshold` | 10 % FPR on validation covers |
| colour images | RS 0.10 / 0.15 → SUSPICIOUS / STEGO | BOSSbase clean 95th pct 0.09; Kodak clean 1/24 above 0.15 |

### Colour images

RS analysis runs on each channel and the rates are averaged. The ML score is
still computed per channel (max over channels) and shown, but by default it
does not vote (domain guard above). With `--trust-ml` it votes the same way it
does on grayscale images.

## Folder scan

`scan_folder` walks the folder (recursive), runs images in parallel in a
**spawn** process pool (forking after LightGBM's OpenMP threads exist can
deadlock, which we hit during development), with one OpenMP thread per worker.
Unreadable files get verdict `ERROR` and do not stop the scan.

## Quarantine (`quarantine()`)

Flagged files are **copied** (or **moved** with `--move`) into the quarantine
folder as `<sha256[:12]>_<name>`, so equal names from different folders never
collide. The SHA-256 is re-computed after the copy and stored as
`integrity_ok`, so the quarantined file is provably the one that was scanned.

## Forensic report (`report.py`)

* `stegoscan_report_<UTC timestamp>.json`: tool version, host, scanned path,
  threshold, summary counts, mean scan time, every result (all scores, reasons,
  evidence, hash), quarantine manifest.
* `stegoscan_report_<UTC timestamp>.html`: self-contained page, sorted by score,
  colour-coded verdicts, decision basis, "why" column, top ML evidence (only
  when the ML voted), short hashes.

## Exit codes (CLI)

`0` nothing flagged as STEGO · `1` at least one STEGO · `2` reveal failed.
