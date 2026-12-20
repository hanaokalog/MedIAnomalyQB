"""Figures of the revision (64^2, single noisy pass K = 1), from the arrays saved with --save_recon (fold 0).

    python make_figures_v35.py --out /work/gr88/g44001/figures_v35

fig2_v35        BraTS: input, mask, and for corruption on/off x QB eps=10/off the reconstruction of one noisy
                pass and its anomaly map (replaces Fig. 2; Reviewer 2 minor 6, Reviewer 3 comment 5)
fig_methods_v35 BraTS: QBAE vs AE-PL vs DAE at 64^2, reconstruction and anomaly map (Reviewer 3 comment 6)
fig_datasets_v35 the other six datasets: one normal and one abnormal image, input, QBAE and AE-PL
                reconstructions and absolute errors (Reviewer 3 comment 7)
Examples are chosen by a fixed rule (no hand picking), written next to each figure (fig_*_examples.txt).
"""
import argparse
import glob
import json
import os

import numpy as np

DNAME = {"rsna": "RSNA", "vin": "VinDr-CXR", "brain": "Brain Tumor", "lag": "LAG", "isic": "ISIC2018",
         "c16": "Camelyon16", "brats": "BraTS2021"}


def runs_index(root):
    idx = []
    for c in glob.glob(os.path.join(root, "*", "*", "fold_0", "runs", "*", "config.json")):
        d = os.path.dirname(c)
        cfg = json.load(open(c))
        m, t = cfg["model"], cfg["train"]
        idx.append(dict(dir=d, project=cfg.get("project"), dataset=cfg["dataset"], model=m["name"],
                        res=int(m["input_size"]), eps=float(m.get("epsilon") or 0), noise=float(t.get("noise_level") or 0),
                        kl=bool(m.get("use_KL_divergence")), arch=m.get("arch", "unet"),
                        bneck=m.get("bottleneck_type", "qb")))
    return idx


def pick(idx, **kw):
    c = [r for r in idx if all(r.get(k) == v for k, v in kw.items())
         and os.path.exists(os.path.join(r["dir"], "test_imgs_f16.npy"))]
    if not c:
        raise SystemExit(f"no run with --save_recon for {kw}")
    return c[0]["dir"]


def load(d, name):
    p = os.path.join(d, name)
    return np.load(p, mmap_mode="r") if os.path.exists(p) else None


def to_img(a):
    """C x H x W float -> H x W (gray) or H x W x 3 in [0, 1] with a fixed display range [-1, 1] -> [0, 1]."""
    a = np.asarray(a, dtype=np.float32)
    lo, hi = (-1.0, 1.0) if a.min() < -0.05 else (0.0, 1.0)
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    return a[0] if a.shape[0] == 1 else np.transpose(a, (1, 2, 0))


def err_map(x, r):
    return np.abs(np.asarray(x, np.float32) - np.asarray(r, np.float32)).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MEDIANOMALY_RESULT_ROOT",
                                                     os.path.expanduser("~/Experiment/MedIAnomaly")))
    ap.add_argument("--out", default="figures_v35")
    ap.add_argument("--n", type=int, default=4, help="BraTS examples")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = runs_index(args.root)
    qb = dict(project="v34_main64", model="unet-qb", res=64, kl=True, arch="unet")

    # ---------------- Fig. 2: BraTS, corruption x QB
    configs = [("corruption on, ε=10", dict(eps=10.0, noise=1.0)), ("corruption on, QB off", dict(eps=1e8, noise=1.0)),
               ("corruption off, ε=10", dict(eps=10.0, noise=0.0)), ("corruption off, QB off", dict(eps=1e8, noise=0.0))]
    dirs = [pick(idx, dataset="brats", **qb, **c) for _, c in configs]
    x = load(dirs[0], "test_imgs_f16.npy")
    y = np.asarray(load(dirs[0], "test_labels.npy")).reshape(-1)
    masks = load(dirs[0], "test_masks.npy")
    names = np.asarray(load(dirs[0], "test_names.npy")).reshape(-1)
    area = np.asarray(masks).reshape(len(y), -1).sum(1)
    ab = np.nonzero((y == 1) & (area > 0))[0]
    # fixed rule: abnormal images at the 20/40/60/80th percentiles of lesion area
    order = ab[np.argsort(area[ab], kind="mergesort")]
    sel = [order[int(q * (len(order) - 1))] for q in np.linspace(0.2, 0.8, args.n)]
    cols = 2 + 2 * len(configs)
    fig, axes = plt.subplots(len(sel), cols, figsize=(1.35 * cols, 1.45 * len(sel)), squeeze=False)
    for i, k in enumerate(sel):
        maps = [np.asarray(load(d, "test_score_maps_draw1_f16.npy")[k, 0], np.float32) for d in dirs]
        vmax = max(np.percentile(m, 99.5) for m in maps)
        axes[i, 0].imshow(to_img(x[k]), cmap="gray")
        axes[i, 1].imshow(np.asarray(masks[k, 0]), cmap="gray")
        for j, d in enumerate(dirs):
            axes[i, 2 + 2 * j].imshow(to_img(load(d, "test_recon_ldp_draw_f16.npy")[k]), cmap="gray")
            axes[i, 3 + 2 * j].imshow(maps[j], cmap="inferno", vmin=0, vmax=vmax)
    titles = ["input", "lesion mask"] + sum([[f"{n}\nreconstruction", f"{n}\nanomaly map"] for n, _ in configs], [])
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=6)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig2_v35.{ext}"), dpi=250)
    plt.close(fig)
    open(os.path.join(args.out, "fig2_v35_examples.txt"), "w").write(
        "BraTS test images at the 20/40/60/80th percentiles of lesion area (64^2, fold 0, one noisy pass):\n"
        + "\n".join(f"{k}\t{names[k]}\tarea={area[k]}" for k in sel) + "\n")

    # ---------------- methods: QBAE vs AE-PL vs DAE on BraTS
    mdirs = [("QBAE (ε=10)", dirs[0], "test_recon_ldp_draw_f16.npy", "test_score_maps_draw1_f16.npy")]
    for name, model in [("AE-PL", "ae-perceptual"), ("DAE", "dae")]:
        d = pick(idx, project="v34_base", dataset="brats", model=model, res=64)
        mdirs.append((name, d, "test_recon_f16.npy", "test_score_maps_f16.npy"))
    cols = 2 + 2 * len(mdirs)
    fig, axes = plt.subplots(len(sel), cols, figsize=(1.35 * cols, 1.45 * len(sel)), squeeze=False)
    for i, k in enumerate(sel):
        axes[i, 0].imshow(to_img(x[k]), cmap="gray")
        axes[i, 1].imshow(np.asarray(masks[k, 0]), cmap="gray")
        for j, (name, d, rf, mf) in enumerate(mdirs):
            mp = np.asarray(load(d, mf)[k, 0], np.float32)
            axes[i, 2 + 2 * j].imshow(to_img(load(d, rf)[k]), cmap="gray")
            axes[i, 3 + 2 * j].imshow(mp, cmap="inferno", vmin=0, vmax=np.percentile(mp, 99.5))   # per method
    titles = ["input", "lesion mask"] + sum([[f"{n}\nreconstruction", f"{n}\nanomaly map"] for n, *_ in mdirs], [])
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=6)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_methods_v35.{ext}"), dpi=250)
    plt.close(fig)

    # ---------------- other datasets: one normal and one abnormal image each
    ds = ["rsna", "vin", "brain", "lag", "isic", "c16"]
    fig, axes = plt.subplots(2 * len(ds), 5, figsize=(1.5 * 5, 1.5 * 2 * len(ds)), squeeze=False)
    lines = []
    for i, d in enumerate(ds):
        qd = pick(idx, dataset=d, **qb, eps=10.0, noise=1.0)
        bd = pick(idx, project="v34_base", dataset=d, model="ae-perceptual", res=64)
        xs = load(qd, "test_imgs_f16.npy")
        yy = np.asarray(load(qd, "test_labels.npy")).reshape(-1)
        sc = np.asarray(load(qd, "test_perceptual_ldp_draws.npy")[:, 0], np.float64)
        nm = np.asarray(load(qd, "test_names.npy")).reshape(-1)
        for r, lab, q in [(0, 1, 0.5), (1, 0, 0.5)]:          # median-score abnormal and normal image
            cand = np.nonzero(yy == lab)[0]
            k = cand[np.argsort(sc[cand], kind="mergesort")[int(q * (len(cand) - 1))]]
            lines.append(f"{d}\t{'abnormal' if lab else 'normal'}\t{k}\t{nm[k]}")
            rq = load(qd, "test_recon_ldp_draw_f16.npy")[k]
            rb = load(bd, "test_recon_f16.npy")[k]
            eq, eb = err_map(xs[k], rq), err_map(xs[k], rb)
            vmax = max(np.percentile(eq, 99.5), np.percentile(eb, 99.5))
            row = 2 * i + r
            panels = [(to_img(xs[k]), "gray", None), (to_img(rq), "gray", None), (eq, "inferno", vmax),
                      (to_img(rb), "gray", None), (eb, "inferno", vmax)]
            for j, (im, cm, vm) in enumerate(panels):
                axes[row, j].imshow(im, cmap=cm if im.ndim == 2 else None, vmin=0 if vm else None, vmax=vm)
                axes[row, j].set_xticks([]); axes[row, j].set_yticks([])
            axes[row, 0].set_ylabel(f"{DNAME[d]}\n{'abnormal' if lab else 'normal'}", fontsize=6.5)
    for j, t in enumerate(["input", "QBAE\nreconstruction", "QBAE\n|error|", "AE-PL\nreconstruction", "AE-PL\n|error|"]):
        axes[0, j].set_title(t, fontsize=7)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"fig_datasets_v35.{ext}"), dpi=250)
    plt.close(fig)
    open(os.path.join(args.out, "fig_datasets_v35_examples.txt"), "w").write(
        "Median-score (QBAE, K = 1) abnormal and normal test image of each dataset (64^2, fold 0):\n" + "\n".join(lines) + "\n")
    print("written to", args.out)


if __name__ == "__main__":
    main()
