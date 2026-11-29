"""Command-line interface.

    python -m stegosentinel hide     --cover photo.png --file secret.txt --out stego.png
    python -m stegosentinel reveal   --image stego.png --out-dir recovered/
    python -m stegosentinel capacity --cover photo.png
    python -m stegosentinel scan     suspicious_folder/ --quarantine quarantine/

The passphrase is read from ``--passphrase``, the ``STEGO_PASSPHRASE``
environment variable, or an interactive prompt (recommended: it does not end
up in your shell history).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

from . import __version__, crypto


def _passphrase(args, confirm: bool) -> str:
    if args.passphrase:
        return args.passphrase
    if os.environ.get("STEGO_PASSPHRASE"):
        return os.environ["STEGO_PASSPHRASE"]
    pw = getpass.getpass("Passphrase: ")
    if confirm and getpass.getpass("Repeat passphrase: ") != pw:
        sys.exit("error: passphrases do not match")
    if not pw:
        sys.exit("error: empty passphrase")
    return pw


def cmd_hide(a) -> int:
    from .stegokit import CapacityError, hide

    if a.file:
        data, name = Path(a.file).read_bytes(), Path(a.file).name
    elif a.text is not None:
        data, name = a.text.encode("utf-8"), "message.txt"
    else:
        sys.exit("error: give --file or --text")
    kdf = {"argon2": crypto.KDF_ARGON2ID, "pbkdf2": crypto.KDF_PBKDF2}[a.kdf]
    try:
        res = hide(a.cover, data, _passphrase(a, confirm=True), a.out, a.method, name, kdf_id=kdf)
    except CapacityError as e:
        sys.exit(f"error: {e}")
    print(f"hid {res.payload_bytes} bytes ('{name}') in {res.out_path} using '{res.method}'")
    print(f"embedded {res.embedded_bits} bits of {res.capacity_bits} available "
          f"-> rate {res.rate:.4f} bits/sample")
    return 0


def cmd_reveal(a) -> int:
    from .stegokit import ExtractionError, reveal

    try:
        res = reveal(a.image, _passphrase(a, confirm=False), a.method)
    except ExtractionError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 2
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(res.filename).name or "payload.bin"   # strip any path components
    target = out_dir / name
    target.write_bytes(res.data)
    print(f"integrity OK (AES-GCM tag verified). method={res.method}")
    print(f"recovered {len(res.data)} bytes -> {target}")
    return 0


def cmd_capacity(a) -> int:
    from .imageio import load_carrier
    from .stegokit import capacity_bytes

    c = load_carrier(a.cover)
    print(f"{a.cover}: {c.pixels.shape} {c.mode}, {c.n_samples} samples")
    print(f"max payload at 100% rate : ~{capacity_bytes(c)} bytes (before compression)")
    for r in (0.05, 0.1, 0.2, 0.4):
        print(f"payload at {r:>4} bits/sample: ~{max(0, int(c.n_samples * r / 8) - crypto.OVERHEAD - 7)} bytes")
    return 0


def cmd_scan(a) -> int:
    from .stegoscan.report import summarise, write_report
    from .stegoscan.scanner import StegoScanner, quarantine

    scanner = StegoScanner(a.model, use_cnn=a.cnn, threshold=a.threshold, trust_ml=a.trust_ml)
    if scanner.detector is None:
        print("warning: no ML model found - using classical tests only "
              "(run scripts/train.py to create models/lgbm_detector.joblib)", file=sys.stderr)
    target = Path(a.target)
    results = (scanner.scan_folder(target, workers=a.workers) if target.is_dir()
               else [scanner._safe_scan(target)])
    manifest = quarantine(results, a.quarantine, a.move, a.include_suspicious) if a.quarantine else []

    if a.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        for r in sorted(results, key=lambda r: r.score, reverse=True):
            extra = f" est.rate={r.estimated_rate:.3f}" if r.estimated_rate is not None else ""
            basis = "" if r.decision_basis == "ml+rs" else f" [{r.decision_basis}]"
            print(f"{r.verdict:<10} score={r.score:.3f}{extra}{basis}  {r.path}")
            for why in r.reasons:
                print(f"           - {why}")
            if r.error:
                print(f"           - {r.error}")
        print(json.dumps(summarise(results)))
    if not a.no_report:
        paths = write_report(results, a.report_dir, target, scanner.threshold, manifest)
        print(f"report: {paths['html']}  |  {paths['json']}", file=sys.stderr)
    if manifest:
        print(f"quarantined {len(manifest)} file(s) into {a.quarantine}", file=sys.stderr)
    return 1 if any(r.verdict == "STEGO" for r in results) else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stegosentinel", description="StegoKit (hide/reveal) + StegoScan (detect)")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hide", help="encrypt a file and hide it in an image")
    h.add_argument("--cover", required=True, help="cover image (PNG/BMP/...)")
    g = h.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", help="file to hide")
    g.add_argument("--text", help="text message to hide")
    h.add_argument("--out", required=True, help="output stego image (lossless: .png/.bmp)")
    h.add_argument("--method", choices=["seq", "random", "lsbm"], default="lsbm")
    h.add_argument("--kdf", choices=["argon2", "pbkdf2"], default="argon2")
    h.add_argument("--passphrase")
    h.set_defaults(func=cmd_hide)

    r = sub.add_parser("reveal", help="extract and decrypt a hidden file")
    r.add_argument("--image", required=True)
    r.add_argument("--out-dir", default=".")
    r.add_argument("--method", choices=["seq", "random", "lsbm"], default=None,
                   help="default: try all")
    r.add_argument("--passphrase")
    r.set_defaults(func=cmd_reveal)

    c = sub.add_parser("capacity", help="how much data fits in an image")
    c.add_argument("--cover", required=True)
    c.set_defaults(func=cmd_capacity)

    s = sub.add_parser("scan", help="detect hidden data in an image or folder")
    s.add_argument("target", help="image file or folder")
    s.add_argument("--model", default=None, help="LightGBM bundle (default models/lgbm_detector.joblib)")
    s.add_argument("--cnn", action="store_true", help="also run the CNN detector (needs torch)")
    s.add_argument("--threshold", type=float, default=None)
    s.add_argument("--trust-ml", action="store_true",
                   help="let the ML model vote on colour images too (it was trained on grayscale; "
                        "expect many false alarms on real colour photos)")
    s.add_argument("--quarantine", help="copy flagged images into this folder")
    s.add_argument("--move", action="store_true", help="move instead of copy when quarantining")
    s.add_argument("--include-suspicious", action="store_true")
    s.add_argument("--report-dir", default="reports")
    s.add_argument("--no-report", action="store_true")
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--json", action="store_true", help="print results as JSON")
    s.set_defaults(func=cmd_scan)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "scan" and a.model is None:
        from .stegoscan.models import DEFAULT_MODEL
        a.model = DEFAULT_MODEL
    if a.cmd == "scan" and not Path(a.target).exists():
        sys.exit(f"error: {a.target} does not exist")
    try:
        return a.func(a)
    except (FileNotFoundError, IsADirectoryError, PermissionError) as e:
        sys.exit(f"error: {e.strerror}: {e.filename}")
    except (ValueError, OSError) as e:      # bad image, lossless check, PIL decode errors
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    sys.exit(main())
