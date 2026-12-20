"""Analysis of the v34 revision experiments (MedIA major revision of the QBAE paper).

    python3 analyze_v34.py                                   # all runs under ~/Experiment/MedIAnomaly
    python3 analyze_v34.py --out analysis_v34 --bootstrap 2000
    python3 analyze_v34.py --no-pixel                        # skip the (slow) BraTS pixel-level metrics

Needs numpy only (matplotlib optional, for the figures). Reads the per-run directories written with -save by the
v34 code (config.json + per-image arrays), caches the per-run metrics in each run directory (analysis_v34.json),
and writes CSV tables, figures and a Markdown summary (report.md) to --out.

Tables (reviewer points in brackets)
  T1 main sweep per configuration and dataset (AUROC mean +- SD over folds)
  T2 label-free selection: leave-one-dataset-out (LODO) vs. test-selected common setting vs. per-dataset oracle [AE 3]
  T3 paired bootstrap of QBAE (LODO and common setting) against AE-PL and DAE at 128^2: CI and p [AE 3, R2 M3]
  T4 factorial corruption x QB x score [AE 1, R2 M4/M5]
  T5 alternative bottlenecks [AE 1/5, R1, R3, R4]
  T6 resolution 64/128/256 for QBAE, QB off, AE-PL, DAE [AE 2, R2 M2]
  T7 BraTS reconstruction error inside lesions vs. healthy tissue across epsilon [R4-3, R1-2]
  T8 measured information sum_i I(z_i; z_i + n_i) vs. the bound N c(eps) [AE 4, R2 M6]
  T9 AUROC vs. number of averaged noise draws K [R2 minor 4]
"""
import argparse
import csv
import glob
import json
import math
import os
import time

import numpy as np

CACHE_NAME = "analysis_v34.json"
R = 128          # primary input size of the tables (set by --res)
K_READOUT = 8    # 1: single noisy pass (first draw), 8: K-averaged (set by --k)
FALLBACK = set() # metrics for which a K = 1 value was missing and the K = 8 value was used
NO_K = {"info_bits", "bound_bits", "n", "n_elements", "grid"}
CACHE_VERSION = 3
DATASETS = ["rsna", "vin", "brain", "lag", "isic", "c16", "brats"]
DNAME = {"rsna": "RSNA", "vin": "VinDr-CXR", "brain": "Brain Tumor", "lag": "LAG", "isic": "ISIC2018",
         "c16": "Camelyon16", "brats": "BraTS2021"}
QB_OFF = 1e8


# ----------------------------------------------------------------------------------------------- metrics
def rankdata(a):
    """Average ranks (1-based), as scipy.stats.rankdata(method='average')."""
    a = np.asarray(a)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(sorter.size, dtype=np.intp)
    inv[sorter] = np.arange(sorter.size)
    a_s = a[sorter]
    obs = np.r_[True, a_s[1:] != a_s[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def auroc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        return float("nan")
    r = rankdata(s)
    n1 = y.sum()
    n0 = y.size - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, s):
    """Step-wise AP as sklearn.metrics.average_precision_score."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.nonzero(np.diff(s))[0], y.size - 1]        # last index of every distinct score
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def hist_ap_dice(pos, neg, n_thresh=200):
    """AP and best Dice from per-bin counts of positive / negative pixels (bins in increasing score).
    Dice as compute_best_dice of the benchmark code: pixels pooled over all test images (normal ones included),
    best of n_thresh thresholds at the quantiles k/n_thresh of all pixel scores, rule score > threshold."""
    tp = np.cumsum(pos[::-1]).astype(np.float64)
    fp = np.cumsum(neg[::-1]).astype(np.float64)
    P = tp[-1]
    keep = (tp + fp) > 0
    tpk, fpk = tp[keep], fp[keep]
    prec = tpk / (tpk + fpk)
    rec = tpk / P
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    # quantile thresholds: bin j holds the k-th quantile; "score > threshold" = bins above j
    cnt = (pos + neg).astype(np.float64)
    num = cnt.sum()
    cum = np.cumsum(cnt)                                   # pixels with bin <= j
    tot_pos = np.cumsum(pos[::-1])[::-1].astype(np.float64)   # positives with bin >= j
    tot_all = np.cumsum(cnt[::-1])[::-1]
    step = num // n_thresh
    best = 0.0
    for k in np.arange(0, num, step):
        j = int(np.searchsorted(cum, k, side="right"))     # bin of the (k+1)-th smallest score
        if j + 1 >= len(cnt):
            continue
        tp_k, pp_k = tot_pos[j + 1], tot_all[j + 1]
        best = max(best, 2 * tp_k / (pp_k + P))
    return ap, float(best)


def c_bound_nats(eps):
    """Per-element bound c(eps) = min{min(eps, eps^2), C(eps)} of Appendix A (nats)."""
    if eps >= 1e7:
        return float("inf")
    b = 1.0 / eps
    C = 0.5 * math.log(2 * math.pi * math.e * (0.25 + 2 * b * b)) - 1 - math.log(2 * b)
    return min(min(eps, eps * eps), C)


def measured_info_bits(hist, eps, chunk=2048):
    """sum_i I(z_i; z_i + Laplace(1/eps)) in bits, with z_i piecewise uniform on the histogram bins (N x nb)."""
    if eps >= 1e7:
        return float("nan")
    nb = hist.shape[1]
    w = 1.0 / nb
    b = 1.0 / eps
    L = 25 * b
    d = min(w / 8, b / 10)
    G = int(math.ceil((1 + 2 * L) / d)) + 1
    if G > 8192:                                   # the output density is smooth when b is large
        d = (1 + 2 * L) / 8191
        G = 8192
    y = -L + d * np.arange(G)                      # grid points = centres of cells [y - d/2, y + d/2)
    # input mass per grid cell: overlap of every histogram bin [k w, (k+1) w) with every cell inside [0, 1]
    jin = np.nonzero((y + d / 2 > 0) & (y - d / 2 < 1))[0]
    lo_c, hi_c = y[jin] - d / 2, y[jin] + d / 2
    lo_b, hi_b = np.arange(nb) * w, (np.arange(nb) + 1) * w
    O = np.clip(np.minimum(hi_b[:, None], hi_c[None]) - np.maximum(lo_b[:, None], lo_c[None]), 0, None) / w  # nb x Gin
    # kernel: Laplace density on a symmetric grid
    kx = d * np.arange(-(G // 2), G // 2 + 1)
    k = np.exp(-np.abs(kx) / b) / (2 * b) * d
    k /= k.sum()
    nfft = int(2 ** math.ceil(math.log2(G + k.size)))
    K = np.fft.rfft(k, nfft)
    h_noise = 1 + math.log(2 * b)
    total = 0.0
    for s in range(0, hist.shape[0], chunk):
        hc = hist[s:s + chunk].astype(np.float64)
        n = hc.sum(1, keepdims=True)
        p = hc / np.maximum(n, 1)                                    # bin probabilities
        dens = np.zeros((hc.shape[0], G))
        dens[:, jin] = p @ O                                         # mass per grid cell
        out = np.fft.irfft(np.fft.rfft(dens, nfft, axis=1) * K, nfft, axis=1)
        off = k.size // 2
        out = np.clip(out[:, off:off + G], 1e-300, None)            # probability mass per grid point
        f = out / d                                                  # density
        hY = -np.sum(out * np.log(f), axis=1)
        total += float(np.sum(np.maximum(hY - h_noise, 0.0)))
    return total / math.log(2)


def quantized_entropy_bits(hist, levels):
    """sum_i H(q_i) for a deterministic quantizer with `levels` levels (STE: 2, FSQ: L), from the histogram."""
    nb = hist.shape[1]
    centers = (np.arange(nb) + 0.5) / nb
    q = np.round(centers * (levels - 1)).astype(int) if levels > 2 else (centers > 0.5).astype(int)
    agg = np.zeros((hist.shape[0], levels))
    for lv in range(levels):
        agg[:, lv] = hist[:, q == lv].sum(1)
    p = agg / np.maximum(agg.sum(1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    return float(H.sum())


def interp_matrix(n_out, n_in):
    """Bilinear (align_corners=False) interpolation matrix n_out x n_in, as torch.nn.functional.interpolate."""
    M = np.zeros((n_out, n_in), dtype=np.float32)
    scale = n_in / n_out
    for i in range(n_out):
        x = (i + 0.5) * scale - 0.5
        x = min(max(x, 0.0), n_in - 1)
        x0 = int(math.floor(x))
        x1 = min(x0 + 1, n_in - 1)
        t = x - x0
        M[i, x0] += 1 - t
        M[i, x1] += t
    return M


def pixel_metrics(maps, masks, grid=None, chunk=128, nbins=1 << 16):
    """Pixel AP and best Dice over all test images, at the native resolution or resampled to `grid`.
    masks must be at the target resolution (native, or `grid`)."""
    n, _, H, W = maps.shape
    M = interp_matrix(grid, H) if grid and grid != H else None

    def chunks():
        for s in range(0, n, chunk):
            m = np.nan_to_num(np.asarray(maps[s:s + chunk, 0], dtype=np.float32), nan=0.0, posinf=6e4, neginf=-6e4)
            if M is not None:
                m = np.einsum("ah,chw,bw->cab", M, m, M, optimize=True)
            yield s, m

    lo, hi = np.inf, -np.inf
    for _, m in chunks():
        lo, hi = min(lo, float(m.min())), max(hi, float(m.max()))
    pos = np.zeros(nbins, np.int64)
    neg = np.zeros(nbins, np.int64)
    scale = (nbins - 1) / max(hi - lo, 1e-12)
    for s, m in chunks():
        g = np.asarray(masks[s:s + m.shape[0], 0]).astype(bool)
        idx = ((m - lo) * scale).astype(np.int64)
        pos += np.bincount(idx[g], minlength=nbins)
        neg += np.bincount(idx[~g], minlength=nbins)
    return hist_ap_dice(pos, neg)


# ----------------------------------------------------------------------------------------------- runs
class Run:
    def __init__(self, d):
        self.dir = d
        c = json.load(open(os.path.join(d, "config.json")))
        m, t = c["model"], c["train"]
        self.dataset = c["dataset"]
        self.model = m["name"]
        self.exp = (c.get("project") or "").replace("v34_", "")
        if self.exp in ("main64", "bneck64", "arch64"):      # v35: 64^2 versions; told apart by self.res
            self.exp = self.exp[:-2]
        self.res = int(m["input_size"])
        self.bneck = m.get("bottleneck_type", "qb") if self.model == "unet-qb" else self.model
        self.eps = float(m.get("epsilon", 0) or 0)
        self.noise = float(t.get("noise_level", 0) or 0)
        self.kl = bool(m.get("use_KL_divergence", False))
        self.fsq = int(m.get("fsq_levels", 4))
        self.fold = int(d.split(os.sep)[-3].replace("fold_", ""))
        self.arch = m.get("arch", "unet") if self.model == "unet-qb" else "-"
        self.id = c.get("wandb_id")
        self.m = {}

    def load(self, name):
        p = os.path.join(self.dir, name)
        return np.load(p, mmap_mode="r") if os.path.exists(p) else None

    @property
    def is_qb(self):
        return self.model == "unet-qb"

    def key(self):
        if self.is_qb:
            b = self.bneck + (str(self.fsq) if self.bneck == "fsq" else "")
            return (self.exp, self.dataset, self.res, b, self.eps, self.noise, self.kl, self.arch)
        return (self.exp, self.dataset, self.res, self.model, 0.0, 0.0, False, "-")


def compute_metrics(run, ctx, pixel=True):
    """Per-run metrics, cached in the run directory. The cache is extended, not rebuilt, when keys are added
    (v35: the K = 1 keys *_k1), so the expensive parts (information estimate, pixel metrics) run only once."""
    cpath = os.path.join(run.dir, CACHE_NAME)
    m = {}
    if os.path.exists(cpath):
        try:
            m = json.load(open(cpath))
        except (OSError, json.JSONDecodeError):
            m = {}
    changed = False

    def need(*keys):
        return any(k not in m for k in keys)

    y = np.asarray(run.load("test_labels.npy")).reshape(-1)
    if need("n"):
        m["n"] = int(y.size); changed = True
    if run.is_qb:
        if need("auroc", "ap"):
            s = run.load("test_perceptual_losses_ldp_avg.npy")
            m["auroc"], m["ap"] = auroc(y, s), average_precision(y, s); changed = True
        if need("auroc_perc_nf", "auroc_l2", "auroc_l2_nf"):
            for f, k in [("test_perceptual_losses.npy", "auroc_perc_nf"), ("test_l2_scores_ldp_avg.npy", "auroc_l2"),
                         ("test_l2_scores.npy", "auroc_l2_nf")]:
                a = run.load(f)
                m[k] = auroc(y, a) if a is not None else float("nan")
            changed = True
        dr = run.load("test_perceptual_ldp_draws.npy")
        if dr is not None and need("auroc_k", "auroc_k1", "ap_k1"):
            dr = np.asarray(dr, dtype=np.float64)
            m["auroc_k"] = [auroc(y, dr[:, :k].mean(1)) for k in range(1, dr.shape[1] + 1)]
            m["auroc_k1"], m["ap_k1"] = m["auroc_k"][0], average_precision(y, dr[:, 0])   # K = 1: first draw
            changed = True
        if need("auroc_l2_k1"):
            a = run.load("test_l2_scores_draw1.npy")              # saved by v35 runs only
            if a is not None:
                m["auroc_l2_k1"] = auroc(y, a); changed = True
        h = run.load("latent_hist_normal.npy")
        if h is not None and need("n_elements"):
            h = np.asarray(h)
            m["n_elements"] = int(h.shape[0])
            if run.bneck == "qb" and run.exp in ("main", "arch") and run.noise > 0 and run.kl:   # ~10-20 s per run
                m["info_bits"] = measured_info_bits(h, run.eps)
                m["bound_bits"] = h.shape[0] * c_bound_nats(run.eps) / math.log(2)
            elif run.bneck in ("ste", "fsq"):
                lv = 2 if run.bneck == "ste" else run.fsq
                m["info_bits"] = quantized_entropy_bits(h, lv)
                m["bound_bits"] = h.shape[0] * math.log2(lv)
            changed = True
    else:
        if need("auroc", "ap"):
            s = run.load("test_scores.npy")
            m["auroc"], m["ap"] = auroc(y, s), average_precision(y, s); changed = True
    if pixel and run.dataset == "brats":
        masks = run.load("test_masks.npy") if run.is_qb else ctx.masks(run.res)
        g = ctx.grid
        gm = ctx.masks(g)
        fg = ctx.foreground(run.res)
        variants = [("", "test_score_maps_ldp_avg_f16.npy" if run.is_qb else "test_score_maps_f16.npy",
                     "test_l2_maps_ldp_avg_f16.npy")]
        if run.is_qb:
            variants.append(("_k1", "test_score_maps_draw1_f16.npy", "test_l2_maps_draw1_f16.npy"))
        for suf, mapf, l2f in variants:
            maps = run.load(mapf)
            if maps is not None and masks is not None and need("pix_ap_native" + suf):
                m["pix_ap_native" + suf], m["dice_native" + suf] = pixel_metrics(maps, masks); changed = True
            if maps is not None and gm is not None and need("pix_ap_grid" + suf):
                m["pix_ap_grid" + suf], m["dice_grid" + suf] = pixel_metrics(maps, gm, grid=g)
                m["grid"] = g; changed = True
            l2 = run.load(l2f) if run.is_qb else None
            if l2 is not None and masks is not None and fg is not None and need("lesion_ratio" + suf):
                m.update({k + suf: v for k, v in lesion_errors(l2, masks, fg, y).items()}); changed = True
    if changed:
        try:
            with open(cpath, "w") as f:
                json.dump(m, f)
        except OSError:
            pass
    run.m = m


def lesion_errors(l2, masks, fg, y, chunk=256):
    """Mean squared error in lesions, in non-lesion brain of the same images, and in brain of normal images."""
    acc = np.zeros(6)
    for s in range(0, l2.shape[0], chunk):
        e = np.asarray(l2[s:s + chunk, 0], dtype=np.float64)
        g = np.asarray(masks[s:s + chunk, 0]).astype(bool)
        f = np.asarray(fg[s:s + chunk]).astype(bool)
        ab = (y[s:s + chunk] == 1)[:, None, None]
        les = g & ab
        healthy_ab = f & ~g & ab
        normal = f & ~ab
        acc += [e[les].sum(), les.sum(), e[healthy_ab].sum(), healthy_ab.sum(), e[normal].sum(), normal.sum()]
    les, hab, nor = acc[0] / max(acc[1], 1), acc[2] / max(acc[3], 1), acc[4] / max(acc[5], 1)
    return {"err_lesion": les, "err_healthy_abnormal": hab, "err_normal": nor, "lesion_ratio": les / max(hab, 1e-12)}


class Context:
    """Masks and brain foreground of the BraTS test set at each resolution, from any run that saved them."""

    def __init__(self, runs):
        self.runs = [r for r in runs if r.dataset == "brats" and r.is_qb]
        self._masks, self._fg = {}, {}
        res = sorted({r.res for r in self.runs})
        self.grid = max(res) if res else None

    def masks(self, res):
        if res not in self._masks:
            self._masks[res] = None
            for r in self.runs:
                if r.res == res and os.path.exists(os.path.join(r.dir, "test_masks.npy")):
                    self._masks[res] = r.load("test_masks.npy")
                    break
        return self._masks[res]

    def foreground(self, res):
        if res not in self._fg:
            self._fg[res] = None
            for r in runs_with(self.runs, res=res):
                im = r.load("test_imgs_f16.npy")
                if im is not None:
                    im = np.asarray(im[:, 0], dtype=np.float32)
                    lo = im.reshape(im.shape[0], -1).min(1)[:, None, None]
                    self._fg[res] = im > lo + 1e-2
                    break
        return self._fg[res]


def runs_with(runs, **kw):
    out = []
    for r in runs:
        if all((getattr(r, k) == v) if not callable(v) else v(getattr(r, k)) for k, v in kw.items()):
            out.append(r)
    return out


# ----------------------------------------------------------------------------------------------- tables
def fmt(x, sd=None, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}" if sd is None else f"{x:.{nd}f} ± {sd:.{nd}f}"


def val(r, key):
    """Metric of a run for the selected readout: the *_k1 value for QBAE when --k 1, else the plain key."""
    if K_READOUT == 1 and r.is_qb and key not in NO_K:
        v = r.m.get("auroc_k1" if key == "auroc" else key + "_k1")
        if v is not None:
            return v
        if r.m.get(key) is not None:
            FALLBACK.add(key)
    return r.m.get(key)


def agg(runs, metric="auroc"):
    v = [val(r, metric) for r in runs]
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def eps_label(e):
    return "QB off" if e >= 1e7 else (f"{e:g}")


def main_configs(runs):
    """Main-sweep configurations (eps, noise, kl) present for every dataset."""
    cfgs = None
    for d in DATASETS:
        c = {(r.eps, r.noise, r.kl) for r in runs_with(runs, exp="main", dataset=d, bneck="qb", res=R, arch="unet")}
        cfgs = c if cfgs is None else cfgs & c
    return sorted(cfgs or [])


def cfg_runs(runs, d, cfg):
    e, n, k = cfg
    return runs_with(runs, exp="main", dataset=d, bneck="qb", res=R, eps=e, noise=n, kl=k, arch="unet")


def qbae_at(runs, res, d=None, eps=10.0):
    """QBAE (U-Net, corruption and KL on) at an input size: from the main sweep if it has that size, else from the
    resolution experiment."""
    kw = dict(bneck="qb", res=res, eps=eps, noise=1.0, kl=True, arch="unet")
    if d is not None:
        kw["dataset"] = d
    rr = runs_with(runs, exp="main", **kw)
    return rr if rr else runs_with(runs, exp="res", **kw)


def paired_bootstrap(groupsA, groupsB, labels, B=2000, seed=0):
    """Mean over datasets of the AUROC difference A - B. For each dataset, groups are lists of per-run score
    arrays on the same test images. Each replicate resamples the test images (stratified by label, shared by A
    and B) and, independently for A and B, the runs. Returns (delta, ci_low, ci_high, two-sided p, per-dataset)."""
    rng = np.random.default_rng(seed)
    ds = [d for d in groupsA if groupsA[d] and groupsB.get(d)]
    point = {d: np.mean([auroc(labels[d], s) for s in groupsA[d]]) - np.mean([auroc(labels[d], s) for s in groupsB[d]])
             for d in ds}
    reps = np.zeros((B, len(ds)))
    for j, d in enumerate(ds):
        y = labels[d]
        i1, i0 = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
        A, Bs = groupsA[d], groupsB[d]
        for b in range(B):
            idx = np.r_[rng.choice(i1, i1.size), rng.choice(i0, i0.size)]
            ya = y[idx]
            ra = [A[k] for k in rng.integers(0, len(A), len(A))]
            rb = [Bs[k] for k in rng.integers(0, len(Bs), len(Bs))]
            reps[b, j] = np.mean([auroc(ya, s[idx]) for s in ra]) - np.mean([auroc(ya, s[idx]) for s in rb])
    mean_rep = reps.mean(1)
    delta = float(np.mean(list(point.values())))
    lo, hi = np.percentile(mean_rep, [2.5, 97.5])
    p = float(min(1.0, 2 * min((mean_rep <= 0).mean(), (mean_rep >= 0).mean())))
    per = {d: (point[d], *np.percentile(reps[:, j], [2.5, 97.5])) for j, d in enumerate(ds)}
    return delta, float(lo), float(hi), p, per


def scores_of(run):
    if run.is_qb:
        if K_READOUT == 1:
            dr = run.load("test_perceptual_ldp_draws.npy")
            if dr is not None:
                return np.asarray(dr[:, 0], dtype=np.float64)
        return np.asarray(run.load("test_perceptual_losses_ldp_avg.npy"), dtype=np.float64)
    return np.asarray(run.load("test_scores.npy"), dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("MEDIANOMALY_RESULT_ROOT",
                                                     os.path.expanduser("~/Experiment/MedIAnomaly")))
    ap.add_argument("--out", default="analysis_v34")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--no-pixel", action="store_true")
    ap.add_argument("--res", type=int, default=64, help="primary input size of the tables (64 or 128)")
    ap.add_argument("--k", type=int, default=1, choices=[1, 8], help="QBAE readout: 1 noisy pass or 8 averaged")
    args = ap.parse_args()
    global R, K_READOUT
    R, K_READOUT = args.res, args.k
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    dirs = sorted(glob.glob(os.path.join(args.root, "*", "*", "fold_*", "runs", "*", "config.json")))
    runs = []
    for c in dirs:
        try:
            r = Run(os.path.dirname(c))
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            print("skip", c, e)
            continue
        if r.exp in ("main", "bneck", "res", "base", "arch"):
            runs.append(r)
    print(f"{len(runs)} runs found")
    ctx = Context(runs)
    ok = []
    for i, r in enumerate(runs):
        try:
            compute_metrics(r, ctx, pixel=not args.no_pixel)
            ok.append(r)
        except Exception as e:                       # incomplete run directory (e.g. a run killed while saving)
            print("  skip (incomplete)", r.dir, type(e).__name__, e)
        if (i + 1) % 50 == 0:
            print(f"  metrics {i + 1}/{len(runs)}  ({time.time() - t0:.0f} s)")
    runs = ok

    # one row per run
    cols = ["exp", "dataset", "res", "bottleneck", "eps", "noise", "kl", "fold", "wandb_id", "auroc", "ap",
            "auroc_perc_nf", "auroc_l2", "auroc_l2_nf", "pix_ap_native", "dice_native", "pix_ap_grid", "dice_grid",
            "lesion_ratio", "err_lesion", "err_healthy_abnormal", "err_normal", "info_bits", "bound_bits", "dir"]
    write_csv(os.path.join(args.out, "runs.csv"), cols,
              [[r.exp, r.dataset, r.res, r.key()[3], r.eps, r.noise, r.kl, r.fold, r.id] +
               [r.m.get(c) for c in cols[9:-1]] + [r.dir] for r in runs])

    labels = {}
    for d in DATASETS:
        rr = runs_with(runs, dataset=d)
        if rr:
            labels[d] = np.asarray(rr[0].load("test_labels.npy")).reshape(-1)
    report = [f"# v34 analysis\n\n{len(runs)} runs, generated {time.strftime('%Y-%m-%d %H:%M')}.\n"
              f"Primary input size {R}². Image-level AUROC (perceptual score), mean ± SD over folds. QBAE readout: "
              + ("K = 1 (a single noisy pass)" if K_READOUT == 1 else "K = 8 averaged noisy passes") + ".\n"]
    dcols = [DNAME[d] for d in DATASETS]

    # ---------------- T1 main sweep
    cfgs = main_configs(runs)
    rows, tab = [], {}
    for cfg in cfgs:
        vals = []
        for d in DATASETS:
            mu, sd, n = agg(cfg_runs(runs, d, cfg))
            tab[(cfg, d)] = mu
            vals.append(fmt(mu, sd))
        mean = np.mean([tab[(cfg, d)] for d in DATASETS]) if all(tab[(cfg, d)] is not None for d in DATASETS) else None
        rows.append([eps_label(cfg[0]), "on" if cfg[1] > 0 else "off", "on" if cfg[2] else "off"] + vals + [fmt(mean)])
    hdr = ["eps", "corruption", "KL"] + dcols + ["mean"]
    write_csv(os.path.join(args.out, "T1_main_sweep.csv"), hdr, rows)
    report.append(f"## T1 Main sweep ({R}², QB layer)\n\n" + md_table(hdr, rows))

    # ---------------- T2 label-free selection
    qb_cfgs = [c for c in cfgs if c[0] < 1e7]
    rows, lodo_cfg = [], {}
    if qb_cfgs and all(tab.get((c, d)) is not None for c in qb_cfgs for d in DATASETS):
        common = max(qb_cfgs, key=lambda c: np.mean([tab[(c, d)] for d in DATASETS]))
        for d in DATASETS:
            others = [x for x in DATASETS if x != d]
            c_star = max(qb_cfgs, key=lambda c: np.mean([tab[(c, x)] for x in others]))
            lodo_cfg[d] = c_star
            oracle = max(qb_cfgs, key=lambda c: tab[(c, d)])
            rows.append([DNAME[d], f"{eps_label(c_star[0])}/{'on' if c_star[1] else 'off'}/{'on' if c_star[2] else 'off'}",
                         fmt(tab[(c_star, d)]), fmt(tab[(common, d)]), fmt(tab[(oracle, d)])])
        mean = lambda f: fmt(np.mean([f(d) for d in DATASETS]))
        rows.append(["**mean**", "", mean(lambda d: tab[(lodo_cfg[d], d)]), mean(lambda d: tab[(common, d)]),
                     mean(lambda d: max(tab[(c, d)] for c in qb_cfgs))])
        hdr = ["dataset", "LODO choice (eps/corr/KL)", "LODO (label-free for the target)",
               f"test-selected common ({eps_label(common[0])}/{'on' if common[1] else 'off'}/{'on' if common[2] else 'off'})",
               "per-dataset oracle"]
        write_csv(os.path.join(args.out, "T2_selection.csv"), hdr, rows)
        report.append("## T2 Configuration selection\n\nLODO: the setting with the best mean AUROC on the other six "
                      "datasets. The test-selected common setting and the oracle are optimistic upper bounds.\n\n"
                      + md_table(hdr, rows))

        # ---------------- T3 paired bootstrap vs baselines at 128^2
        rows = []
        for name, choose in [("QBAE (LODO)", lambda d: lodo_cfg[d]), ("QBAE (common, test-selected)", lambda d: common)]:
            A = {d: [scores_of(r) for r in cfg_runs(runs, d, choose(d))] for d in DATASETS}
            for base in ["ae-perceptual", "dae"]:
                Bg = {d: [scores_of(r) for r in runs_with(runs, exp="base", dataset=d, model=base, res=R)]
                      for d in DATASETS}
                if not all(Bg.values()):
                    continue
                delta, lo, hi, p, per = paired_bootstrap(A, Bg, labels, B=args.bootstrap)
                rows.append([name + f" at {R}²", f"{base} at {R}²", fmt(delta, nd=4), f"[{lo:.4f}, {hi:.4f}]", f"{p:.3f}"] +
                            [f"{per[d][0]:+.3f} [{per[d][1]:+.3f}, {per[d][2]:+.3f}]" for d in DATASETS])
        # same test at matched input sizes 64^2 and 256^2 (QBAE eps 10 from the resolution experiment)
        for res in [x for x in (64, 128, 256) if x != R]:
            A = {d: [scores_of(r) for r in qbae_at(runs, res, d)] for d in DATASETS}
            if not all(A.values()):
                continue
            for base in ["ae-perceptual", "dae"]:
                Bg = {d: [scores_of(r) for r in runs_with(runs, exp="base", dataset=d, model=base, res=res)]
                      for d in DATASETS}
                if not all(Bg.values()):
                    continue
                delta, lo, hi, p, per = paired_bootstrap(A, Bg, labels, B=args.bootstrap)
                rows.append([f"QBAE ε=10 at {res}²", f"{base} at {res}²", fmt(delta, nd=4), f"[{lo:.4f}, {hi:.4f}]",
                             f"{p:.3f}"] + [f"{per[d][0]:+.3f} [{per[d][1]:+.3f}, {per[d][2]:+.3f}]" for d in DATASETS])
        if rows:
            hdr = ["QBAE", "baseline", "Δ mean AUROC", "95% CI", "p"] + dcols
            write_csv(os.path.join(args.out, "T3_bootstrap.csv"), hdr, rows)
            report.append(f"## T3 Paired bootstrap against the baselines at matched input size\n\n{args.bootstrap} replicates; test "
                          "images resampled (stratified, shared), runs resampled independently per method.\n\n"
                          + md_table(hdr, rows))

    # ---------------- T4 factorial
    rows = []
    for noise in [1.0, 0.0]:
        for eps in [10.0, QB_OFF]:
            for metric, sname in [("auroc", "perceptual"), ("auroc_l2", "L2")]:
                vals, means = [], []
                for d in DATASETS:
                    mu, sd, _ = agg(runs_with(runs, exp="main", dataset=d, bneck="qb", res=R, eps=eps, noise=noise,
                                              kl=True), metric)
                    vals.append(fmt(mu, sd))
                    means.append(mu)
                rows.append(["on" if noise else "off", "QB ε=10" if eps < 1e7 else "QB off", sname] + vals +
                            [fmt(np.mean(means)) if None not in means else "–"])
    hdr = ["corruption", "bottleneck", "score"] + dcols + ["mean"]
    write_csv(os.path.join(args.out, "T4_factorial.csv"), hdr, rows)
    report.append(f"## T4 Factorial: corruption × QB × score ({R}², KL on)\n\n" + md_table(hdr, rows))

    # ---------------- T5 bottlenecks
    rows = []
    variants = [("QB ε=10", dict(exp="main", bneck="qb", eps=10.0, kl=False)),
                ("QB off", dict(exp="main", bneck="qb", eps=QB_OFF, kl=False))]
    for b, e in [("unbounded", 1.0), ("unbounded", 10.0), ("hash", 1.0), ("hash", 10.0)]:
        variants.append((f"{b} ε={e:g}", dict(exp="bneck", bneck=b, eps=e)))
    variants += [("STE (1 bit)", dict(exp="bneck", bneck="ste")),
                 ("FSQ L=4 (2 bits)", dict(exp="bneck", bneck="fsq", fsq=4)),
                 ("FSQ L=8 (3 bits)", dict(exp="bneck", bneck="fsq", fsq=8))]
    for noise in [1.0, 0.0]:
        for name, kw in variants:
            vals, means, info = [], [], []
            for d in DATASETS:
                rr = runs_with(runs, dataset=d, res=R, noise=noise, arch=lambda a: a in ("unet", "-"), **kw)
                mu, sd, _ = agg(rr)
                vals.append(fmt(mu, sd))
                means.append(mu)
                ib = [r.m.get("info_bits") for r in rr if r.m.get("info_bits") is not None]
                info += ib
            rows.append(["on" if noise else "off", name] + vals +
                        [fmt(np.mean(means)) if None not in means else "–",
                         f"{np.mean(info):,.0f}" if info else "–"])
    hdr = ["corruption", "bottleneck"] + dcols + ["mean", "measured bits (mean)"]
    write_csv(os.path.join(args.out, "T5_bottlenecks.csv"), hdr, rows)
    report.append(f"## T5 Alternative bottlenecks at the same positions ({R}², KL off, 5 folds)\n\n" + md_table(hdr, rows))

    # ---------------- T6 resolution
    rows = []
    for name, kw in [("QBAE ε=10", dict(bneck="qb", eps=10.0)), ("QB off", dict(bneck="qb", eps=QB_OFF)),
                     ("AE-PL", dict(model="ae-perceptual")), ("DAE", dict(model="dae"))]:
        for res in [64, 128, 256]:
            if "bneck" in kw:
                rr_all = qbae_at(runs, res, eps=kw["eps"])
            else:
                rr_all = runs_with(runs, exp="base", res=res, **kw)
            vals, means = [], []
            for d in DATASETS:
                mu, sd, _ = agg([r for r in rr_all if r.dataset == d])
                vals.append(fmt(mu, sd))
                means.append(mu)
            pa, psd, _ = agg([r for r in rr_all if r.dataset == "brats"], "pix_ap_grid")
            rows.append([name, f"{res}²"] + vals + [fmt(np.mean(means)) if None not in means else "–", fmt(pa, psd)])
    hdr = ["method", "input"] + dcols + ["mean", f"BraTS pixel AP ({ctx.grid}² grid)"]
    write_csv(os.path.join(args.out, "T6_resolution.csv"), hdr, rows)
    report.append("## T6 Resolution\n\nPixel AP of all methods evaluated on the same grid "
                  "(maps upsampled bilinearly, masks of the finest resolution).\n\n" + md_table(hdr, rows))

    # ---------------- T7 lesion errors
    rows = []
    for noise in [1.0, 0.0]:
        for e in sorted({r.eps for r in runs_with(runs, exp="main", dataset="brats", bneck="qb")}):
            rr = runs_with(runs, exp="main", dataset="brats", bneck="qb", res=R, eps=e, noise=noise, kl=True, arch="unet")
            if not rr:
                continue
            r_mu, r_sd, _ = agg(rr, "lesion_ratio")
            rows.append(["on" if noise else "off", eps_label(e), fmt(agg(rr, "err_lesion")[0], nd=4),
                         fmt(agg(rr, "err_healthy_abnormal")[0], nd=4), fmt(agg(rr, "err_normal")[0], nd=4),
                         fmt(r_mu, r_sd, nd=2), fmt(agg(rr, "auroc")[0])])
    hdr = ["corruption", "eps", "MSE lesion", "MSE healthy tissue (abnormal images)", "MSE brain (normal images)",
           "lesion / healthy", "AUROC"]
    write_csv(os.path.join(args.out, "T7_lesion_errors.csv"), hdr, rows)
    report.append(f"## T7 BraTS reconstruction error inside and outside lesions ({R}², KL on)\n\n"
                  "A larger ratio means the lesion is reconstructed worse than the surrounding healthy tissue.\n\n"
                  + md_table(hdr, rows))

    # ---------------- T8 information
    rows = []
    for e in sorted({r.eps for r in runs_with(runs, exp="main", bneck="qb") if r.eps < 1e7}):
        rr = runs_with(runs, exp="main", bneck="qb", res=R, eps=e, noise=1.0, kl=True, arch="unet")
        per = []
        for d in DATASETS:
            v = [r.m.get("info_bits") for r in rr if r.dataset == d and r.m.get("info_bits") is not None]
            per.append(f"{np.mean(v):,.0f}" if v else "–")
        bnd = [r.m.get("bound_bits") for r in rr if r.m.get("bound_bits")]
        rows.append([eps_label(e), f"{bnd[0]:,.0f}" if bnd else "–"] + per)
    hdr = ["eps", "bound N·c(ε) [bits]"] + [f"measured, {DNAME[d]}" for d in DATASETS]
    write_csv(os.path.join(args.out, "T8_information.csv"), hdr, rows)
    report.append(f"## T8 Measured information Σᵢ I(zᵢ; zᵢ+nᵢ) vs. the bound (single pass, {R}², corruption and KL on)\n\n"
                  "zᵢ distribution: 128-bin histogram of the noise-free QB inputs over the normal test images. "
                  "Still an upper bound on I(X; X̂) by Proposition 3, but computed from the trained encoder. "
                  "K averaged passes can carry up to K times this.\n\n" + md_table(hdr, rows))

    # ---------------- T9 K
    rows = []
    for d in DATASETS:
        rr = [r for r in runs_with(runs, exp="main", dataset=d, bneck="qb", res=R, eps=10.0, noise=1.0, kl=True, arch="unet")
              if r.m.get("auroc_k")]
        if rr:
            ak = np.array([r.m["auroc_k"] for r in rr])
            rows.append([DNAME[d]] + [f"{x:.3f}" for x in ak.mean(0)])
    if rows:
        hdr = ["dataset"] + [f"K={k}" for k in range(1, len(rows[0]))]
        write_csv(os.path.join(args.out, "T9_K.csv"), hdr, rows)
        report.append("## T9 AUROC vs. number of averaged noise draws K (common setting)\n\n" + md_table(hdr, rows))

    # ---------------- T10 architecture independence: U-Net vs ViT at the same N and epsilon
    rows = []
    for e in [1.0, 3.0, 10.0, 30.0, QB_OFF]:
        for arch, exp in [(f"U-Net ({ {64: 6, 128: 7, 256: 8}.get(R, '?') } levels, skips)", "main"), ("ViT (no conv, no skips)", "arch")]:
            rr_all = runs_with(runs, exp=exp, bneck="qb", res=R, eps=e, noise=1.0, kl=True)
            if not rr_all:
                continue
            vals, means = [], []
            for d in DATASETS:
                mu, sd, _ = agg([r for r in rr_all if r.dataset == d])
                vals.append(fmt(mu, sd))
                means.append(mu)
            info = [r.m.get("info_bits") for r in rr_all
                    if r.m.get("info_bits") is not None and not math.isnan(r.m.get("info_bits"))]
            bnd = [r.m.get("bound_bits") for r in rr_all if r.m.get("bound_bits") and math.isfinite(r.m.get("bound_bits"))]
            rows.append([eps_label(e), arch] + vals + [fmt(np.mean(means)) if None not in means else "–",
                                                       f"{np.mean(info):,.0f}" if info else "–",
                                                       f"{bnd[0]:,.0f}" if bnd else "–"])
    hdr = ["eps", "network"] + dcols + ["mean", "measured bits (mean)", "bound N·c(ε)"]
    write_csv(os.path.join(args.out, "T10_architecture.csv"), hdr, rows)
    report.append(f"## T10 Architecture independence: same N = 2 per pixel ({2 * R * R:,}) and ε, U-Net vs. ViT autoencoder "
                  f"({R}², corruption and KL on)\n\n" + md_table(hdr, rows))

    figures(runs, args.out)
    if FALLBACK:
        report.insert(1, "**Note:** K = 1 values were not saved for " + ", ".join(sorted(FALLBACK)) +
                      " in some runs (v34 runs at 128²); the K = 8 values are shown for those.\n")
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(report))
    print(f"done in {time.time() - t0:.0f} s -> {args.out}/report.md")


def figures(runs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no figures")
        return
    # lesion ratio vs eps
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for noise, ls in [(1.0, "-"), (0.0, "--")]:
        es, mu, sd, au = [], [], [], []
        for e in sorted({r.eps for r in runs_with(runs, exp="main", dataset="brats", bneck="qb") if r.eps < 1e7}):
            rr = runs_with(runs, exp="main", dataset="brats", bneck="qb", res=R, eps=e, noise=noise, kl=True, arch="unet")
            m, s, n = agg(rr, "lesion_ratio")
            if n:
                es.append(e); mu.append(m); sd.append(s); au.append(agg(rr)[0])
        if es:
            lab = f"corruption {'on' if noise else 'off'}"
            ax[0].errorbar(es, mu, yerr=sd, ls=ls, marker="o", label=lab, capsize=2)
            ax[1].plot(es, au, ls=ls, marker="o", label=lab)
    for a, t in zip(ax, ["lesion / healthy-tissue MSE (BraTS)", "image AUROC (BraTS)"]):
        a.set_xscale("log"); a.set_xlabel("ε"); a.set_title(t, fontsize=10); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_lesion_ratio.png"), dpi=150); plt.close(fig)
    # information vs eps
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    es = sorted({r.eps for r in runs_with(runs, exp="main", bneck="qb") if r.eps < 1e7})
    if es:
        N = 32768
        ax.plot(es, [N * c_bound_nats(e) / math.log(2) for e in es], "k-", label="bound N·c(ε)")
        for d in DATASETS:
            pts = [(e, np.mean(v)) for e in es
                   for v in [[r.m["info_bits"] for r in runs_with(runs, exp="main", dataset=d, bneck="qb", res=R,
                                                                    eps=e, noise=1.0, kl=True) if r.m.get("info_bits")]]
                   if v]
            if pts:
                ax.plot(*zip(*pts), marker=".", lw=1, label=DNAME[d])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ε"); ax.set_ylabel("bits")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_information.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
