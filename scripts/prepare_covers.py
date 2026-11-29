"""Prepare cover images: BOSSbase 1.01 (512x512 PGM) -> 256x256 grayscale PNG.

Usage:
    python scripts/prepare_covers.py --src /path/to/BOSSbase_1.01 --out data/covers --n 10000

Download BOSSbase (1.6 GB) from:
    https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip
Any folder of photos also works (they are converted to grayscale and
centre-cropped/resized).
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.imageio import iter_images  # noqa: E402


def _convert(args):
    src, dst, size = args
    img = Image.open(src).convert("L")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img.resize((size, size), Image.LANCZOS).save(dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/covers")
    ap.add_argument("--n", type=int, default=10000, help="max number of images")
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    srcs = list(iter_images(a.src))[: a.n]
    if not srcs:
        sys.exit(f"no images found in {a.src} (pgm/png/jpg/bmp...)")
    jobs = [(p, out / f"{i:05d}.png", a.size) for i, p in enumerate(srcs)]
    with ProcessPoolExecutor() as ex:
        for k, _ in enumerate(ex.map(_convert, jobs, chunksize=32), 1):
            if k % 1000 == 0:
                print(f"  {k}/{len(jobs)}")
    print(f"wrote {len(jobs)} covers to {out}")


if __name__ == "__main__":
    main()
