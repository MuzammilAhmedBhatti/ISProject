# Live demo script (in-class evaluation, ~8 minutes)

Preparation (before class): `pip install -r requirements.txt`, run
`python -m pytest -q` once, and open a terminal in the repo root.

```bash
export STEGO_PASSPHRASE='correct horse battery staple'   # Windows PowerShell: $env:STEGO_PASSPHRASE='...'
mkdir -p demo/scanme
echo "Quarterly payroll export - CONFIDENTIAL" > demo/secret.txt
```

## Part 1: attack (StegoKit), ~3 min

1. **Capacity:** `python -m stegosentinel capacity --cover samples/covers/boss_00021.png`
2. **Hide** with the stealthiest method:
   `python -m stegosentinel hide --cover samples/covers/boss_00021.png --file demo/secret.txt --out demo/scanme/holiday.png --method lsbm`
3. **Looks identical:** open both images side by side (or use the GUI Hide tab,
   which also shows the map of changed pixels: max change = 1 level).
4. **Extract with the right key:**
   `python -m stegosentinel reveal --image demo/scanme/holiday.png --out-dir demo/out` → "integrity OK"
5. **Wrong key fails:**
   `STEGO_PASSPHRASE=guess python -m stegosentinel reveal --image demo/scanme/holiday.png --out-dir demo/out`
6. **Tamper detection:** change 2 % of the pixels by one level (invisible),
   then reveal again. Extraction is refused because the GCM tag no longer matches:
   ```bash
   python -c "from PIL import Image; import numpy as np; a=np.array(Image.open('demo/scanme/holiday.png')); a.flat[::50]^=1; Image.fromarray(a).save('demo/tampered.png')"
   python -m stegosentinel reveal --image demo/tampered.png --out-dir demo/out
   ```
   Talking point: flipping a *single* random pixel usually changes nothing,
   because a 40-byte payload uses only ~1 % of the samples. Integrity covers the
   payload bits, not every pixel.

## Part 2: defence (StegoScan), ~3 min

1. Build a mixed folder: clean images plus stego images at different rates:
   ```bash
   cp samples/covers/boss_00003.png samples/covers/boss_00011.png samples/covers/boss_00016.png samples/covers/boss_00030.png demo/scanme/
   python -m stegosentinel hide --cover samples/covers/boss_00023.png --file README.md --out demo/scanme/report_scan.png --method random
   python -m stegosentinel hide --cover samples/covers/boss_00024.png --file README.md --out demo/scanme/team_photo.png --method seq
   ```
2. **Scan and quarantine:**
   `python -m stegosentinel scan demo/scanme --quarantine demo/quarantine --report-dir demo/reports`
   Expected: `report_scan.png` and `team_photo.png` → **STEGO** (RS ≈ 0.37–0.40, ML p = 1.00);
   the 4 clean photos → **CLEAN**; `holiday.png` (40-byte LSB-matching payload,
   0.013 bpp) → **CLEAN**. That last one is a talking point: tiny LSBM payloads
   evade every detector, as the results table predicts.
3. Open the HTML report in `demo/reports/`: verdicts, scores, estimated
   payload size, "why" column, top ML evidence, SHA-256.
4. GUI: `streamlit run app/streamlit_app.py` → Scan tab → upload `team_photo.png`:
   the RS block map lights up at the top, where sequential embedding starts.

## Part 3: findings, ~2 min

Show `results/figures/auc_vs_rate.png` and `results/figures/generalisation.png`:

* LSB replacement (seq/random) is detected almost perfectly from 0.1 bpp up,
  both by RS analysis and by the ML model.
* LSB matching defeats chi-square and RS completely (AUC ≈ 0.5).
* The model trained **without** LSB matching drops sharply on it. Only a model
  that has seen the technique catches it. *An attacker who changes technique
  beats a detector trained on yesterday's techniques.*
* Small payloads (0.05 bpp ≈ 400 bytes in 256×256) stay hard for every detector.

Optional honest moment: `python -m stegosentinel scan samples/covers/boss_00013.png --no-report`
is a *clean* photo that the model flags (score 0.994). This is one of the ~4 % false
positives, and it shows why scores are evidence, not proof.

If someone uploads **their own colour photo** in the GUI: the scanner shows a blue
note that the ML model is not used for colour images, and decides with RS
analysis instead. Clean photos come out CLEAN. Photos with LSB replacement are
caught. That's the designed behaviour, explained in the findings below.

## Likely questions

* *Why not JPEG?* LSBs do not survive JPEG compression. JPEG steganography works on DCT
  coefficients, which is out of scope (stretch goal).
* *Can StegoScan read the message?* No. It only detects that embedding happened;
  the content is AES-256-GCM encrypted.
* *False positives?* The threshold is set for 5 % false alarms on validation
  images (4 % measured on test). On real colour photos the ML model false-alarmed
  on 21/24, so colour images are judged by RS only (4 % false alarms there).
* *Why isn't LSB matching caught in colour photos?* Our only detectors for it are
  learned, and they were trained on grayscale images. Fixing this needs colour
  training data: a planned extension.
