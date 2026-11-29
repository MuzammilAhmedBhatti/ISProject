# Contribution statements

> **DRAFT: each member must review and rewrite their own statement.** The brief
> requires every team member to submit a statement of their *own*
> contribution. The split below follows the phase plan in the approved
> proposal. Edit it to match what each person actually did.

| phase | work | owner (per proposal) |
|---|---|---|
| 1 | Crypto layer and three embedding methods (StegoKit) | Mohammad Ibrahim Salman |
| 2 | Dataset generation and classical tests (chi-square, RS) | Muzammil Ahmed Bhatti |
| 3 | Feature extraction, LightGBM and CNN training | Muhammad Ali Mahoon |
| 4 | Scanner, report, GUI, evaluation and write-up | All |

## Mohammad Ibrahim Salman (23L-0723)

Files: `stegosentinel/crypto.py`, `stegosentinel/imageio.py`,
`stegosentinel/stegokit/`, `tests/test_crypto.py`, `tests/test_stegokit.py`,
`docs/modules/crypto.md`, `docs/modules/embedding.md`.

*Statement:* _(write in your own words: what you designed, implemented,
tested, and what you learned)_

## Muzammil Ahmed Bhatti (23L-0688)

Files: `stegosentinel/stegoscan/classical.py`, `stegosentinel/stegoscan/dataset.py`,
`scripts/prepare_covers.py`, `scripts/build_features.py`, threshold calibration,
`docs/modules/stegoscan_classical.md`.

*Statement:* _(…)_

## Muhammad Ali Mahoon (23L-0531)

Files: `stegosentinel/stegoscan/features.py`, `models.py`, `cnn.py`,
`scripts/train.py`, `scripts/train_cnn.py`, `docs/modules/stegoscan_ml.md`,
`docs/modules/stegoscan_cnn.md`.

*Statement:* _(…)_

## Shared (phase 4)

`stegosentinel/stegoscan/scanner.py`, `report.py`, `cli.py`,
`app/streamlit_app.py`, `scripts/evaluate.py`, `docs/SECURITY_ANALYSIS.md`,
`docs/ARCHITECTURE.md`, `docs/USAGE.md`, `docs/DEMO_SCRIPT.md`.
