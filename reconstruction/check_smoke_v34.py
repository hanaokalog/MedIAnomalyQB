"""Check the per-run outputs written by the v34 code (smoke test or real runs).

    python check_smoke_v34.py --hours 6            # run directories modified in the last 6 hours
    python check_smoke_v34.py --root ~/Experiment/MedIAnomaly --hours 0   # all of them

For every run directory: which files exist, their shapes, whether the per-image arrays agree in length,
and the image-level AUROC recomputed from the saved scores (so it can be compared with the log / wandb).
"""
import argparse
import glob
import os
import time

import numpy as np

QB_FILES = ["test_names.npy", "test_labels.npy", "test_perceptual_losses.npy", "test_perceptual_losses_ldp_avg.npy",
            "test_perceptual_ldp_draws.npy", "test_l2_scores.npy", "test_l2_scores_ldp_avg.npy"]
QB_PIXEL_FILES = ["test_score_maps_ldp_avg_f16.npy", "test_l2_maps_ldp_avg_f16.npy", "test_masks.npy"]
BASE_FILES = ["test_names.npy", "test_labels.npy", "test_scores.npy"]
BASE_PIXEL_FILES = ["test_score_maps_f16.npy"]


def _roc_auc(y, s):
    # Mann-Whitney U with average ranks for ties (= sklearn.metrics.roc_auc_score); numpy only
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc(labels, s):
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(s)):
        return "non-finite scores"
    return f"{_roc_auc(np.asarray(labels).reshape(-1).astype(int), s):.4f}"


def check(run_dir):
    model = run_dir.split(os.sep)[-4]
    dataset = run_dir.split(os.sep)[-5]
    is_qb = model == "unet-qb"
    pixel = dataset == "brats"
    expected = (QB_FILES + (QB_PIXEL_FILES if pixel else [])) if is_qb else \
               (BASE_FILES + (BASE_PIXEL_FILES if pixel else []))
    print(f"\n{run_dir}\n  dataset={dataset} model={model}")
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg_path):
        import json
        c = json.load(open(cfg_path))
        m, t = c.get("model", {}), c.get("train", {})
        print(f"  config: input={m.get('input_size')} bottleneck={m.get('bottleneck_type')} eps={m.get('epsilon')} "
              f"KL={m.get('use_KL_divergence')} corruption={t.get('noise_level')} epochs={t.get('epochs')} "
              f"project={c.get('project')}")
    ok = True
    arrays = {}
    for f in expected:
        p = os.path.join(run_dir, f)
        if not os.path.exists(p):
            print(f"  MISSING {f}")
            ok = False
            continue
        a = np.load(p, mmap_mode="r", allow_pickle=True)
        arrays[f] = a
        print(f"  {f:40s} {str(a.shape):24s} {a.dtype}")
    if "test_labels.npy" not in arrays:
        return False
    labels = np.asarray(arrays["test_labels.npy"]).reshape(-1)
    n = len(labels)
    for f, a in arrays.items():
        if a.shape[0] != n:
            print(f"  LENGTH MISMATCH {f}: {a.shape[0]} vs {n} labels")
            ok = False
    if is_qb:
        for f in ["test_perceptual_losses_ldp_avg.npy", "test_perceptual_losses.npy",
                  "test_l2_scores_ldp_avg.npy", "test_l2_scores.npy"]:
            if f in arrays:
                print(f"  AUROC {f[5:-4]:32s} {auroc(labels, arrays[f])}")
        if "test_perceptual_ldp_draws.npy" in arrays:
            d = np.asarray(arrays["test_perceptual_ldp_draws.npy"], dtype=np.float64)
            print("  AUROC vs K (mean of the first k draws): " +
                  ", ".join(f"k={k}: {auroc(labels, d[:, :k].mean(1))}" for k in (1, 2, 4, d.shape[1])))
            if "test_perceptual_losses_ldp_avg.npy" in arrays:
                diff = np.abs(d.mean(1) - np.asarray(arrays["test_perceptual_losses_ldp_avg.npy"])).max()
                print(f"  draws.mean == ldp_avg ? max |diff| = {diff:.2e}")
                ok &= diff < 1e-4
    elif "test_scores.npy" in arrays:
        print(f"  AUROC scores {auroc(labels, arrays['test_scores.npy'])}")
    if pixel and "test_masks.npy" in arrays:
        m = np.asarray(arrays["test_masks.npy"]).reshape(n, -1).astype(bool)
        for f in ["test_l2_maps_ldp_avg_f16.npy"]:
            if f in arrays:
                e = np.asarray(arrays[f], dtype=np.float32).reshape(n, -1)
                has = m.any(1)
                inside = e[m].mean()
                outside = e[~m & has[:, None]].mean()
                print(f"  L2 error inside lesions {inside:.4g}, outside (same images) {outside:.4g}, "
                      f"ratio {inside / max(outside, 1e-12):.2f}")
    print("  => OK" if ok else "  => PROBLEM")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MEDIANOMALY_RESULT_ROOT",
                                                     os.path.expanduser("~/Experiment/MedIAnomaly")))
    ap.add_argument("--hours", type=float, default=6.0, help="only run directories modified in the last H hours (0 = all)")
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(args.root, "*", "*", "fold_*", "runs", "*")))
    if args.hours > 0:
        dirs = [d for d in dirs if time.time() - os.path.getmtime(d) < args.hours * 3600]
    if not dirs:
        print("no run directories found under", args.root)
        return
    results = [check(d) for d in dirs]
    print(f"\n{sum(results)}/{len(results)} run directories OK")


if __name__ == "__main__":
    main()
