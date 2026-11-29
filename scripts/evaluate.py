"""Evaluate every detector on the held-out test covers.

For each (method, rate) condition the test set is *balanced*: all test covers
(label 0) + their stego versions at that method/rate (label 1). Reported:
accuracy, precision, recall, F1 (at each detector's operating threshold) and
ROC-AUC (threshold-free). The generalisation experiment compares the model
trained with LSB matching against the one that has never seen it.

Usage:
    python scripts/evaluate.py --features data/features.npz --covers data/covers --n 6000
    python scripts/evaluate.py --no-cnn        # skip the CNN
Outputs: results/metrics.json, results/RESULTS.md, results/figures/*.png
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegosentinel.imageio import load_gray  # noqa: E402
from stegosentinel.stegoscan.classical import chi_square_attack, rs_estimate  # noqa: E402
from stegosentinel.stegoscan.dataset import METHODS, RATES, make_stego, split_covers, variant_seed  # noqa: E402
from stegosentinel.stegoscan.models import Detector  # noqa: E402
from stegosentinel.stegoscan.scanner import CHI_STRONG, RS_OVERRIDE, RS_STRONG  # noqa: E402

CONDS = [("cover", 0.0)] + [(m, r) for m in METHODS for r in RATES]


def _classical(args):
    cid, path = args
    x = load_gray(path)
    out = []
    for m, r in CONDS:
        img = x if m == "cover" else make_stego(x, m, r, variant_seed(cid, m, r))
        chi = chi_square_attack(img)
        out.append((cid, m, r, chi.p_full, chi.seq_length_estimate, rs_estimate(img)))
    return out


def metrics(y, score, thr):
    pred = (score >= thr).astype(int)
    auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan")
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred, zero_division=0), "auc": auc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--covers", default="data/covers")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--models", default="models")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures/markdown from metrics.json")
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        res = json.loads((out / "metrics.json").read_text())
        write_markdown(res, out / "RESULTS.md")
        plot(res, out / "figures")
        return

    d = dict(np.load(a.features))
    test = d["split"] == "test"
    key = lambda cid, m, r: (int(cid), str(m), round(float(r), 3))  # noqa: E731
    rows = {key(c, m, r): i for i, (c, m, r) in
            enumerate(zip(d["cover_id"], d["method"], d["rate"])) if test[i]}

    # ---- scores from every detector, indexed like `rows` -------------------
    scores: dict[str, dict] = {}
    thresholds = {}
    idx = np.array(sorted(rows.values()))
    for name, f in (("LightGBM (all methods)", "lgbm_detector.joblib"),
                    ("LightGBM (seq+random only)", "lgbm_lsb_only.joblib")):
        det = Detector.load(Path(a.models) / f)
        p = det.predict_proba(d["X"][idx])
        scores[name] = dict(zip(idx, p))
        thresholds[name] = det.threshold
        if name.startswith("LightGBM (all"):
            rate_pred = dict(zip(idx, det.predict_rate(d["X"][idx])))
            lgbm_all = det

    paths = sorted(Path(a.covers).glob("*.png"))[: a.n]
    _, test_ids = split_covers(len(paths))
    t0 = time.time()
    chi_s, rs_s, comb = {}, {}, {}
    with ProcessPoolExecutor() as ex:
        for res in ex.map(_classical, [(c, paths[c]) for c in test_ids], chunksize=8):
            for cid, m, r, pfull, seqlen, rs in res:
                i = rows[key(cid, m, r)]
                chi_s[i] = pfull
                rs_s[i] = rs
                classical = float(np.clip(0.75 + rs, 0, 0.999)) if rs > RS_OVERRIDE else 0.0
                comb[i] = max(classical, scores["LightGBM (all methods)"][i])
    print(f"classical tests done in {time.time() - t0:.0f}s")
    scores["Chi-square attack"] = chi_s; thresholds["Chi-square attack"] = 0.99
    scores["RS analysis"] = rs_s; thresholds["RS analysis"] = RS_STRONG
    scores["StegoScan (combined)"] = comb; thresholds["StegoScan (combined)"] = lgbm_all.threshold

    if not a.no_cnn and (Path(a.models) / "cnn_detector.pt").exists():
        from stegosentinel.stegoscan.cnn import CNNDetector
        cnn = CNNDetector.load(Path(a.models) / "cnn_detector.pt")
        t0, cs = time.time(), {}
        for cid in test_ids:
            x = load_gray(paths[cid])
            imgs = [x if m == "cover" else make_stego(x, m, r, variant_seed(cid, m, r)) for m, r in CONDS]
            for (m, r), p in zip(CONDS, cnn.predict_proba(np.stack(imgs))):
                cs[rows[key(cid, m, r)]] = float(p)
        scores["CNN"] = cs; thresholds["CNN"] = cnn.threshold
        print(f"CNN done in {time.time() - t0:.0f}s")

    # ---- metrics ------------------------------------------------------------
    cover_idx = [rows[key(c, "cover", 0)] for c in test_ids]
    results = {"n_test_covers": len(test_ids), "thresholds": thresholds, "conditions": {}}
    for m in METHODS:
        for r in RATES:
            st_idx = [rows[key(c, m, r)] for c in test_ids]
            y = np.r_[np.zeros(len(cover_idx)), np.ones(len(st_idx))]
            cond = {}
            for name, s in scores.items():
                sc = np.array([s[i] for i in cover_idx + st_idx])
                cond[name] = metrics(y, sc, thresholds[name])
            cond["rate_mae"] = float(np.mean([abs(rate_pred[i] - r) for i in st_idx]))
            results["conditions"][f"{m}@{r}"] = cond
    # False-positive rate on clean covers for each detector.
    results["false_positive_rate"] = {n: float(np.mean([s[i] >= thresholds[n] for i in cover_idx]))
                                      for n, s in scores.items()}
    # Scan speed of the full pipeline.
    from stegosentinel.stegoscan.scanner import StegoScanner
    sc = StegoScanner(Path(a.models) / "lgbm_detector.joblib")
    t0 = time.perf_counter()
    for c in test_ids[:100]:
        sc.scan_image(paths[c])
    results["scan_ms_per_image_256x256"] = round((time.perf_counter() - t0) * 10, 1)

    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    write_markdown(results, out / "RESULTS.md")
    plot(results, out / "figures")
    print(f"wrote {out / 'RESULTS.md'}")


def write_markdown(res, path):
    dets = [k for k in next(iter(res["conditions"].values())) if k != "rate_mae"]
    L = ["# StegoScan evaluation results", "",
         f"Test set: {res['n_test_covers']} held-out BOSSbase covers (256x256 gray) and their stego "
         "versions. Each cell is a balanced cover-vs-stego test at one method and payload rate (bpp).", "",
         "Generated by `scripts/evaluate.py` - do not edit by hand.", ""]
    for metric in ("accuracy", "auc", "f1"):
        L += [f"## {metric.upper() if metric != 'accuracy' else 'Accuracy'}", "",
              "| condition | " + " | ".join(dets) + " |", "|---|" + "---|" * len(dets)]
        for c, v in res["conditions"].items():
            L.append(f"| {c} | " + " | ".join(f"{v[d][metric]:.3f}" for d in dets) + " |")
        L.append("")
    L += ["## Precision / recall (StegoScan combined)", "", "| condition | precision | recall |", "|---|---|---|"]
    for c, v in res["conditions"].items():
        s = v["StegoScan (combined)"]
        L.append(f"| {c} | {s['precision']:.3f} | {s['recall']:.3f} |")
    L += ["", "## False-positive rate on clean covers", "", "| detector | FPR | threshold |", "|---|---|---|"]
    for d, f in res["false_positive_rate"].items():
        L.append(f"| {d} | {f:.3f} | {res['thresholds'][d]:.2f} |")
    L += ["", "## Embedding-rate estimate (LightGBM regressor, mean absolute error in bpp)", "",
          "| condition | MAE |", "|---|---|"]
    for c, v in res["conditions"].items():
        L.append(f"| {c} | {v['rate_mae']:.3f} |")
    L += ["", f"Full scan pipeline: **{res['scan_ms_per_image_256x256']} ms per 256x256 image** "
          "(single process, includes file hashing, classical tests, features and ML).", ""]
    Path(path).write_text("\n".join(L))


def plot(res, fig_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    dets = [k for k in next(iter(res["conditions"].values())) if k != "rate_mae"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, m in zip(axes, METHODS):
        for d in dets:
            ax.plot(RATES, [res["conditions"][f"{m}@{r}"][d]["auc"] for r in RATES], marker="o", label=d)
        ax.set_title(f"method = {m}"); ax.set_xlabel("payload (bits per pixel)"); ax.grid(alpha=.3)
        ax.set_xscale("log"); ax.set_xticks(RATES); ax.set_xticklabels([str(r) for r in RATES])
        ax.minorticks_off()
    axes[0].set_ylabel("ROC-AUC"); axes[0].set_ylim(0.4, 1.01)
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "auc_vs_rate.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = dict(zip(METHODS, ("#1f77b4", "#2ca02c", "#d62728")))
    for d, ls in (("LightGBM (all methods)", "-"), ("LightGBM (seq+random only)", "--")):
        for m in METHODS:
            ax.plot(RATES, [res["conditions"][f"{m}@{r}"][d]["accuracy"] for r in RATES], ls, marker="o",
                    color=colors[m], label=f"{d} on {m}")
    ax.set_xscale("log"); ax.set_xticks(RATES); ax.set_xticklabels([str(r) for r in RATES]); ax.minorticks_off()
    ax.set_xlabel("payload (bpp)"); ax.set_ylabel("accuracy"); ax.grid(alpha=.3)
    ax.set_title("Generalisation: trained without LSB matching (dashed)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(fig_dir / "generalisation.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
