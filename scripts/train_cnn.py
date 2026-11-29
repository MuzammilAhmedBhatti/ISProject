"""Train the comparison CNN detector on cover/stego pairs generated on the fly.

Usage:
    python scripts/train_cnn.py --covers data/covers --n 6000 --epochs 12
    python scripts/train_cnn.py --methods seq random --out models/cnn_lsb_only.pt

Needs PyTorch (CPU is fine; ~2-4 min per epoch on 4 cores with 128x128 crops).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.imageio import load_gray  # noqa: E402
from stegosentinel.stegoscan.cnn import CNNDetector, StegoCNN, require_torch  # noqa: E402
from stegosentinel.stegoscan.dataset import RATES, make_stego, split_covers  # noqa: E402


def main():
    require_torch()
    import torch
    import torch.nn.functional as F

    ap = argparse.ArgumentParser()
    ap.add_argument("--covers", default="data/covers")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32, help="pairs per batch")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--methods", nargs="+", default=["seq", "random", "lsbm"])
    ap.add_argument("--out", default="models/cnn_detector.pt")
    ap.add_argument("--max-minutes", type=float, default=60)
    a = ap.parse_args()

    torch.manual_seed(0)
    paths = sorted(Path(a.covers).glob("*.png"))[: a.n]
    train_ids, _ = split_covers(len(paths))
    covers = np.stack([load_gray(paths[i]) for i in train_ids])
    print(f"loaded {len(covers)} training covers")

    model = StegoCNN()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3,
                            weight_decay=1e-4)
    steps_per_epoch = len(covers) // a.batch
    if steps_per_epoch == 0:
        sys.exit(f"only {len(covers)} training covers - need at least --batch ({a.batch}); "
                 f"use more covers or a smaller --batch")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * steps_per_epoch)
    rng = np.random.default_rng(1)
    t0 = time.time()
    for ep in range(a.epochs):
        # Curriculum: big payloads first, then the full range.
        rates = (0.4,) if ep < 2 else ((0.2, 0.4) if ep < 4 else RATES)
        model.train()
        perm = rng.permutation(len(covers))
        tot, correct, seen = 0.0, 0, 0
        for s in range(steps_per_epoch):
            idx = perm[s * a.batch:(s + 1) * a.batch]
            xs, ys = [], []
            for i in idx:
                c = covers[i]
                st = make_stego(c, rng.choice(a.methods), float(rng.choice(rates)),
                                int(rng.integers(1 << 31)))
                r0, c0 = rng.integers(0, c.shape[0] - a.crop + 1, size=2)
                k = int(rng.integers(4))
                for img, lab in ((c, 0), (st, 1)):
                    patch = np.rot90(img[r0:r0 + a.crop, c0:c0 + a.crop], k)
                    xs.append(patch); ys.append(lab)
            x = torch.from_numpy(np.stack(xs).astype(np.float32) - 128)[:, None]
            y = torch.tensor(ys)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); seen += len(y)
            correct += (logits.argmax(1) == y).sum().item()
        print(f"epoch {ep + 1}/{a.epochs} rates={rates} loss={tot / seen:.4f} "
              f"acc={correct / seen:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        CNNDetector(model, 0.5, {"methods": a.methods, "epochs_done": ep + 1}).save(a.out)
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time budget reached, stopping early")
            break
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
