# Architecture

## 1. System overview

```
                         ┌──────────────────────────── StegoKit (attack) ─────────────────────────────┐
 secret file ──► zlib ──► AES-256-GCM (key = Argon2id(passphrase, salt)) ──► [len‖packet] bit-stream ──►
                                                                                                      │
 cover.png ──────────────────────────────────────────────────────────────► embed: seq | random | lsbm ─► stego.png
                                                                                                      │
                         ┌──────────────────────────── StegoScan (defence) ───────────────────────────┘
 stego.png / folder ──► SHA-256 ──► chi-square · RS ─┐
                               └──► SRM-lite features ─► LightGBM (+ rate regressor, TreeSHAP)
                               └──► (CNN) ───────────┴─► score ─► verdict ─► quarantine + JSON/HTML report

 Training loop:  BOSSbase covers ──► dataset.make_stego (same embed code) ──► labelled features ──► models/
```

Images produced with StegoKit's embedding code, together with the clean
originals, form the labelled dataset StegoScan is trained and tested on. Labels
are therefore exact.

## 2. Components

| layer | module | responsibility | docs |
|---|---|---|---|
| crypto | `crypto.py` | KDF, AES-GCM packet, plaintext framing | [crypto.md](modules/crypto.md) |
| I/O | `imageio.py` | load as `Carrier` (embeddable pixels + untouched alpha), lossless save | [embedding.md](modules/embedding.md) |
| embedding | `stegokit/methods.py` | sample order, LSB replacement / matching, bit packing | [embedding.md](modules/embedding.md) |
| framing | `stegokit/api.py` | length header, capacity, hide/reveal, method auto-detect | [embedding.md](modules/embedding.md) |
| classical | `stegoscan/classical.py` | chi-square prefix scan, RS, block RS map | [stegoscan_classical.md](modules/stegoscan_classical.md) |
| features | `stegoscan/features.py` | 1259-dim residual co-occurrence + LSB scalars | [stegoscan_ml.md](modules/stegoscan_ml.md) |
| models | `stegoscan/models.py`, `cnn.py` | LightGBM bundle, CNN, explanations | [stegoscan_ml.md](modules/stegoscan_ml.md), [stegoscan_cnn.md](modules/stegoscan_cnn.md) |
| product | `stegoscan/scanner.py`, `report.py` | decision logic, folder scan, quarantine, reports | [scanner_and_report.md](modules/scanner_and_report.md) |
| interfaces | `cli.py`, `app/streamlit_app.py` | CLI and GUI | [USAGE.md](USAGE.md) |
| pipeline | `scripts/*.py` | covers → features → train → evaluate | [USAGE.md](USAGE.md) |

Dependency direction: `interfaces → stegokit / stegoscan → crypto, imageio`.
`stegoscan` imports only `stegokit.methods` (to generate training data), never
the crypto layer.

## 3. Data formats

**Stego bit-stream** (written in method order):

```
| uint32 BE: L | L bytes packet |
packet = | ver 1B | kdf 1B | salt 16B | nonce 12B | AES-GCM( flags 1B | name_len 2B | name | data ) ‖ tag 16B |
```

**Model bundle** (`models/lgbm_detector.joblib`, joblib dict): `clf`
(LGBMClassifier), `reg` (LGBMRegressor), `threshold`, `trained_on`, `metadata`,
`n_features` (checked on load).

**Feature file** (`data/features.npz`): `X` (N×1259 float32), `y`, `cover_id`,
`method`, `rate`, `split`.

## 4. Key design decisions

| decision | alternatives | why |
|---|---|---|
| Encrypt-then-embed with AES-GCM | plain LSB, AES-CBC+HMAC | random-looking bits (no structure for the detector), integrity, one primitive |
| Argon2id default, PBKDF2 fallback | scrypt, PBKDF2 only | memory-hard; PBKDF2 keeps it working without `argon2-cffi` |
| Fixed-salt PBKDF2 for position seed | random salt | the extractor must find positions before reading anything; content is still protected by the salted KDF |
| Length header, no magic bytes | magic marker | a constant marker would be a detection signature |
| Lossless output only | allow JPEG | JPEG destroys LSBs; refusing is safer than producing broken files |
| Random bits for training data | real AES per image | statistically identical, ~100× faster |
| Split by cover id | random row split | avoids content leakage between train and test |
| LightGBM on SRM-lite | full SRM (34k dims) + ensemble classifier | 1259 dims fit in memory and train in ~1 min on a laptop |
| ML threshold at 5 % FPR | max balanced accuracy | the balanced-accuracy threshold flagged 12 % of clean photos |
| Chi-square does not vote | equal vote | 33 % FPR measured on clean covers |
| Spawn process pool | fork | fork + OpenMP deadlock observed |
| SUSPICIOUS band at 10 % FPR | 0.6 × threshold | the guess labelled 34 % of clean test images SUSPICIOUS or worse |
| Domain guard: colour → RS only | let ML vote everywhere | ML flagged 21/24 clean real colour photos; RS stayed reliable |
| Tile grid for planes > 512² | whole-plane features | 12 MP scan: 45 s → 4 s, same calibrated regime (256×256) |
| RS saturation fallback (scanner only) | plain quadratic | quadratic returns 0 at ~100 % embedding; features keep the plain version so the models stay valid |

## 5. Extending

* **New embedding method:** add it to `methods.METHODS` and `embed_bits`, then to
  `dataset.METHODS`; rebuild features; it appears in the evaluation tables.
* **New detector:** add scoring to `scripts/evaluate.py` (and optionally to
  `StegoScanner.scan_image`).
* **JPEG (stretch goal, not done):** needs DCT-domain embedding (e.g. on
  quantised coefficients) and different features (DCTR/GFR).
