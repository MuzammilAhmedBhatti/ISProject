"""Generate stego variants for every cover and extract StegoScan features.

For each cover image we compute features for:
    the clean cover  +  3 methods x 4 payload rates  = 13 rows

Covers are split by id (never by row) so that a cover and its stego versions
always land in the same split - otherwise the model could "memorise" content.

Usage:
    python scripts/build_features.py --covers data/covers --n 6000 --out data/features.npz
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.imageio import load_gray  # noqa: E402
from stegosentinel.stegoscan.dataset import (METHODS, RATES, make_stego, split_covers,  # noqa: E402
                                               variant_seed)
from stegosentinel.stegoscan.features import N_FEATURES, extract_features  # noqa: E402


def _one_cover(args):
    cid, path = args
    x = load_gray(path)
    rows = [(extract_features(x), 0, cid, "cover", 0.0)]
    for m in METHODS:
        for r in RATES:
            s = make_stego(x, m, r, variant_seed(cid, m, r))
            rows.append((extract_features(s), 1, cid, m, r))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--covers", default="data/covers")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--test-frac", type=float, default=1 / 3)
    ap.add_argument("--out", default="data/features.npz")
    a = ap.parse_args()

    paths = sorted(Path(a.covers).glob("*.png"))[: a.n]
    n = len(paths)
    rows_per = 1 + len(METHODS) * len(RATES)
    X = np.zeros((n * rows_per, N_FEATURES), np.float32)
    y = np.zeros(n * rows_per, np.int8)
    cover_id = np.zeros(n * rows_per, np.int32)
    method = np.empty(n * rows_per, dtype="<U6")
    rate = np.zeros(n * rows_per, np.float32)

    t0, k = time.time(), 0
    with ProcessPoolExecutor() as ex:
        for i, rows in enumerate(ex.map(_one_cover, enumerate(paths), chunksize=16), 1):
            for f, lab, cid, m, r in rows:
                X[k], y[k], cover_id[k], method[k], rate[k] = f, lab, cid, m, r
                k += 1
            if i % 500 == 0:
                print(f"  {i}/{n} covers  ({time.time() - t0:.0f}s)", flush=True)

    _, test_covers = split_covers(n, a.test_frac)
    split = np.where(np.isin(cover_id, test_covers), "test", "train")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=X, y=y, cover_id=cover_id, method=method, rate=rate, split=split)
    print(f"saved {k} rows x {N_FEATURES} features -> {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
