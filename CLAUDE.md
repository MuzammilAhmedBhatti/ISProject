# CLAUDE.md — project context for AI assistants and new contributors

Read this first. It explains what the project is, where everything lives, and
the rules that keep the code and the results consistent.

## What this is

**StegoSentinel** — term project for *CS3002 Information Security, Fall 2026*
(FAST-NUCES Lahore, sections BCS-7H/7K). Team: Mohammad Ibrahim Salman
(23L-0723), Muzammil Ahmed Bhatti (23L-0688), Muhammad Ali Mahoon (23L-0531).

Two halves of one covert-channel story (red team vs blue team):

| part | role | what it does |
|---|---|---|
| **StegoKit** (`stegosentinel/stegokit/`) | attack | hides any file in a PNG/BMP after AES-256-GCM encryption (Argon2id/PBKDF2 key). 3 methods: `seq`, `random`, `lsbm` |
| **StegoScan** (`stegosentinel/stegoscan/`) | defence | scores images for hidden data: chi-square, RS analysis, LightGBM on SRM-lite features, small CNN; folder scan, quarantine, forensic report |

The key experiment: a detector trained on LSB *replacement* (seq+random) is
tested on LSB *matching* it has never seen → measures how detection breaks
when the attacker changes technique.

Original documents (do not edit): `_IS F26 - Term Project.docx` (assignment
brief) and `StegoSentinel - Term Project Proposal.docx` (approved proposal).

## Repository map

```
stegosentinel/            Python package (all importable code)
  crypto.py               AES-256-GCM packet format + KDFs
  imageio.py              lossless image load/save, Carrier dataclass
  cli.py, __main__.py     `python -m stegosentinel {hide,reveal,capacity,scan}`
  stegokit/methods.py     the 3 embedding methods (bit-level)
  stegokit/api.py         hide()/reveal(): length header + packet framing
  stegoscan/classical.py  chi-square attack, RS analysis, block RS map
  stegoscan/features.py   1259-dim SRM-lite feature vector
  stegoscan/models.py     LightGBM classifier+regressor bundle, TreeSHAP explain
  stegoscan/cnn.py        optional PyTorch CNN (fixed high-pass first layer)
  stegoscan/dataset.py    stego generation for training (random bits), splits
  stegoscan/scanner.py    per-image decision logic, folder scan, quarantine
  stegoscan/report.py     JSON + HTML forensic report
app/streamlit_app.py      GUI (Hide / Reveal / Scan tabs)
scripts/                  data + training + evaluation pipeline (run in order)
  prepare_covers.py  ->  build_features.py  ->  train.py / train_cnn.py  ->  evaluate.py
  evaluate_realphotos.py   out-of-domain test on real colour photos (Kodak)
models/                   trained models (committed so the scanner works out of the box)
results/                  RESULTS.md, metrics.json, figures/, REALPHOTOS.md (generated)
samples/covers/           12 BOSSbase test-split images for demos and tests
tests/                    pytest suite
docs/                     architecture, usage, security analysis, per-module explanations
data/                     (git-ignored) covers + features.npz, regenerate with scripts/
```

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 43 tests, ~10 s
python -m stegosentinel hide --cover samples/covers/boss_00011.png --text "hi" --out /tmp/s.png
python -m stegosentinel reveal --image /tmp/s.png --out-dir /tmp/out
python -m stegosentinel scan samples/covers --report-dir reports
streamlit run app/streamlit_app.py
```

Full pipeline (≈20 min on 4 cores): see `docs/USAGE.md` §4.

## Invariants — do not break these

1. **Bit-stream format** (`stegokit/api.py`): `uint32 length || packet`, read in
   the method's sample order. Changing it breaks every existing stego image.
2. **Packet format** (`crypto.py`): `ver|kdf|salt16|nonce12|ct||tag16`, header is
   GCM associated data. Bump `VERSION` if it changes.
3. **Sample order**: flat raster order of the (H, W[, 3]) array; alpha is never
   touched. `random`/`lsbm` use a PBKDF2-seeded PCG64 permutation.
4. **Feature vector** (`features.py`): 1259 floats. Any change ⇒ rebuild
   `data/features.npz` and retrain; `Detector.load` refuses mismatched models.
5. **Splits** are by cover id (`dataset.split_covers`, seed 0, 1/3 test). Never
   evaluate on training covers. `samples/covers` are test-split images.
6. Steganalysis runs on raw colour planes — never convert RGB→gray first.
7. Scanner thresholds in `scanner.py` were calibrated on *training* covers;
   the ML threshold is chosen for 5 % FPR on a validation split.
8. Results in `results/` are generated; re-run `scripts/evaluate.py` (and
   `evaluate_realphotos.py`) instead of editing numbers by hand, and update
   `docs/SECURITY_ANALYSIS.md` if they move.
9. **Domain guard:** the ML models only vote on single-channel images; colour
   images are judged by RS (`scanner.py`, measured in `results/REALPHOTOS.md`).
   Do not remove it without re-running the real-photo evaluation.
10. Features call `rs_estimate(..., saturation_fallback=False)`: the plain RS
    quadratic the models were trained with. The scanner uses the fallback.
11. Planes > 512×512 are scored on a 4×4 grid of 256×256 tiles (`_analysis_units`).

## Conventions

- Python ≥ 3.10, NumPy-vectorised code, type hints, docstrings that explain *why*.
- New detector? Add it to `scripts/evaluate.py` so it appears in the tables.
- Keep `docs/modules/*.md` in sync with the module it explains.
- Datasets/large artefacts never go in git (`data/`, `reports/`, `quarantine/`).
