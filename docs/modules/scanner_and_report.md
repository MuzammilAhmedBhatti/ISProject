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
verdict:  score ≥ t → STEGO   ·   score ≥ 0.6 t → SUSPICIOUS   ·   else CLEAN
```

`t` is the model threshold (5 % FPR on validation); `--threshold` overrides it.

### Decision rules and their calibration

| rule | threshold | origin |
|---|---|---|
| ML p(stego) | ≈ model's `threshold` | 5 % FPR on validation covers |
| RS override | RS rate > 0.25 | 99th percentile of clean training covers |
| RS evidence | RS rate > 0.15 | text only |
| chi-square evidence | p > 0.99 | text only (too many false positives to vote) |
| sequential evidence | prefix run ≥ 5 % *and* first prefix p > 0.99 | text only |

### Colour images

The ML model was trained on grayscale planes. For RGB we score each channel
separately and take the maximum. A payload spread over R, G and B raises the
score in every channel.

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
  colour-coded verdicts, "why" column, top ML evidence, short hashes.

## Exit codes (CLI)

`0` nothing flagged as STEGO · `1` at least one STEGO · `2` reveal failed.
