"""Learning curves of the 64^2 main runs from wandb (revision, Reviewer 2 minor 5: overfitting).

    python export_curves_v35.py --out /work/gr88/g44001/figures_v35

Finds the runs through their config.json (wandb id), downloads the logged history of the common setting
(eps 10, corruption on, KL on) and of QB off, and writes
  curves_v35.csv           one row per run and epoch
  fig_curves_v35.png/.pdf  per dataset: training loss, test normal-image score, test AUROC (K = 1) vs epoch
Needs network access to wandb.ai and WANDB_API_KEY.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

ENTITY = "hanaoka-tky-the-university-of-tokyo-hospital"
DATASETS = ["rsna", "vin", "brain", "lag", "isic", "c16", "brats"]
DNAME = {"rsna": "RSNA", "vin": "VinDr-CXR", "brain": "Brain Tumor", "lag": "LAG", "isic": "ISIC2018",
         "c16": "Camelyon16", "brats": "BraTS2021"}
KEYS = ["train/loss", "train/loss_perceptual", "normal_score", "abnormal_score", "AUC_perceptual_ldp"]


def find_runs(root):
    out = []
    for c in glob.glob(os.path.join(root, "*", "unet-qb", "fold_*", "runs", "*", "config.json")):
        cfg = json.load(open(c))
        m, t = cfg["model"], cfg["train"]
        if cfg.get("project") != "v34_main64" or not m.get("use_KL_divergence") or float(t.get("noise_level", 0)) != 1.0:
            continue
        eps = float(m["epsilon"])
        if eps not in (10.0, 1e8):
            continue
        out.append(dict(dataset=cfg["dataset"], eps=eps, fold=int(c.split(os.sep)[-4].replace("fold_", "")),
                        id=cfg["wandb_id"], project=cfg["project"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MEDIANOMALY_RESULT_ROOT",
                                                     os.path.expanduser("~/Experiment/MedIAnomaly")))
    ap.add_argument("--out", default="figures_v35")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import wandb
    api = wandb.Api(timeout=60)
    runs = find_runs(args.root)
    print(len(runs), "runs")
    rows = []
    for r in runs:
        try:
            h = list(api.run(f"{ENTITY}/{r['project']}/{r['id']}").scan_history())   # all logged rows
        except Exception as e:                       # a run missing on the server should not stop the export
            print("skip", r["id"], e)
            continue
        for rec in h:
            if "_step" not in rec:
                continue
            row = dict(r, epoch=int(rec["_step"]))
            for k in KEYS:
                v = rec.get(k)
                row[k] = float(v) if isinstance(v, (int, float)) else ""
            rows.append(row)
    cols = ["dataset", "eps", "fold", "id", "epoch"] + KEYS
    with open(os.path.join(args.out, "curves_v35.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("rows:", len(rows))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("train/loss_perceptual", "training perceptual loss\n(corrupted inputs)"),
              ("normal_score", "test normal-image score\n(lower = better reconstruction)"),
              ("AUC_perceptual_ldp", "test AUROC (K = 1)")]
    fig, axes = plt.subplots(len(panels), len(DATASETS), figsize=(2.4 * len(DATASETS), 2.1 * len(panels)),
                             squeeze=False)
    for j, d in enumerate(DATASETS):
        for eps, col, lab in [(10.0, "C0", "QB ε=10"), (1e8, "C3", "QB off")]:
            for i, (k, title) in enumerate(panels):
                ax = axes[i, j]
                series = {}
                for row in rows:
                    if row["dataset"] == d and row["eps"] == eps and row[k] != "":
                        series.setdefault(row["fold"], []).append((row["epoch"], row[k]))
                for n, (fold, pts) in enumerate(sorted(series.items())):
                    pts.sort()
                    ax.plot(*zip(*pts), color=col, lw=0.9, alpha=0.7, marker="." if k != "train/loss_perceptual" else None,
                            ms=3, label=lab if n == 0 else None)
                if i == 0:
                    ax.set_title(DNAME[d], fontsize=9)
                if j == 0:
                    ax.set_ylabel(title, fontsize=7.5)
                ax.tick_params(labelsize=6.5)
                if i == len(panels) - 1:
                    ax.set_xlabel("epoch", fontsize=7.5)
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_curves_v35.{ext}"), dpi=200)
    print("written to", args.out)


if __name__ == "__main__":
    main()
