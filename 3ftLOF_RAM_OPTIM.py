#!/usr/bin/env python3
"""
LOF TP−FP sweep with per-blank evaluation and memory-safe parallel bootstrap (float32-optimized).

Behavior:

- Reads all sample CSVs from SAMPLE_DIR (SAMPLE_PATTERN).
- Reads all blank CSVs from BLANK_DIR (BLANK_PATTERN).
- For each blank file:
    * Fit GAM on that blank (full data).
    * Apply GAM to that blank + all samples (chunked).
    * Build 3-feature LOF space.
    * Train LOF for candidate k values.
    * Bootstrap objective: mean(TP_rate - FP_rate)
          TP_rate = TP / N_sample_subsample
          FP_rate = FP / N_blank (for this blank)
    * Select best k for that blank.
    * Plot global and per-file diagnostics.
    * Write outputs under OUT_DIR_ROOT/<blank_basename>/.

Diagnostics:
    - Bottom global histogram panel:
          Avg TP per sample file − FP (this blank)
      (visual aid only; does NOT affect k selection)

Performance / Memory:

- Uses float32 for:
    m/z, I_zscored, baseline, residual, z_sigma, and feature matrices.
- Keeps temporary high-precision operations in float64 where numerically useful
  (e.g. adaptive_sigma internals, hashing).
- Bootstrap uses:
    * Pre-binned index structure (no N-sized masks per replicate).
    * Threaded Parallel with bounded concurrency.

Config knobs:

- SAMPLE_READ_N_JOBS: parallel CSV load for samples.
- GAM_PRED_N_CORES: 1–4 processes for GAM.predict (chunked).
- BOOTSTRAP_N_JOBS + BOOTSTRAP_MAX_THREADS: bootstrap concurrency (threads).
"""

import os
import re
import json
import logging
import warnings
from time import time
from glob import glob
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.stats import binned_statistic
from sklearn.neighbors import LocalOutlierFactor
from joblib import Parallel, delayed, parallel_backend
from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use("Agg")
from matplotlib import gridspec
import matplotlib.pyplot as plt

# Try xxhash, else use fast mixing fallback
try:
    import xxhash
    _use_xxhash = True
except ImportError:
    warnings.warn("xxhash not found; using a fast 64-bit mixing fallback for hashing.")
    _use_xxhash = False

# Import your normalization & GAM
from Routines.MDL.calculate_mdl import calculate_gams_blank, data_normalize

# ---------- CONFIGURATION --------------------------------------------------
SAMPLE_DIR             = "/home/rajat/MEGA_download/csv_big_data/sorted_data/group_002"
SAMPLE_PATTERN         = "*.csv"

BLANK_DIR              = "/home/rajat/MEGA_download/csv_big_data/sorted_data/group_046"
BLANK_PATTERN          = "*.csv"

OUT_DIR_ROOT           = "/home/rajat/icbm-ocean/TESTING/src/subsampleoptG002/"
os.makedirs(OUT_DIR_ROOT, exist_ok=True)

NEIGHBOURS             = np.arange(10, 35, 5)
BOOTSTRAPS             = 20

# Bootstrap threading (memory-safe with pre-binned sampler)
BOOTSTRAP_N_JOBS       = 32    # requested
BOOTSTRAP_MAX_THREADS  = 20    # safety cap

# Sample reading parallelism
SAMPLE_READ_N_JOBS     = 50

# GAM prediction parallelism (chunked)
GAM_PRED_N_CORES       = 4     # 1–4 recommended

BIN_DA        = 15.0
CAP_SAMPLE    = 100_000
MIN_FRAC      = 0.2
MIN_PER_BIN   = 5
SEED          = 42
MAX_TRAIN     = 3_000_000
SIGMA_FLOOR   = 1e-6
PER_CAP_PLOT  = 200_000
HIST_STEP     = 50
BATCH_PRED    = 200_000
PLOT_DPI      = 120
# --------------------------------------------------------------------------

GLOBAL_RNG = np.random.default_rng(SEED)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("lof3")

# ---------------------------- Utilities -----------------------------------

def _safe_name(path_or_name: str) -> str:
    base = os.path.splitext(os.path.basename(path_or_name))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)

def stratify_fast(mz_arr, per_cap, rng_seed):
    """
    Original stratified sampler (used for plotting etc).
    Returns full-length boolean mask.
    """
    rng = np.random.default_rng(rng_seed)
    if len(mz_arr) == 0:
        return np.zeros(0, dtype=bool)

    mz_min = float(mz_arr.min())
    idx = ((mz_arr - mz_min) // BIN_DA).astype(int)
    nbin = int(idx.max()) + 1 if len(idx) else 0

    counts   = np.bincount(idx, minlength=nbin)
    keep_cap = np.minimum(counts, per_cap)
    keep_min = np.maximum((counts * MIN_FRAC).astype(int), MIN_PER_BIN)
    keep_num = np.minimum(keep_cap, keep_min)

    rnd  = rng.random(len(mz_arr)).astype(np.float32)
    mask = np.zeros(len(mz_arr), dtype=bool)

    for b in range(nbin):
        sel = (idx == b)
        k   = int(keep_num[b])
        if k <= 0:
            continue
        scores = rnd[sel]
        if k >= scores.size:
            mask[sel] = True
        else:
            thresh    = np.partition(scores, k-1)[k-1]
            mask[sel] = (scores < thresh)

    return mask

def _mix64(x):
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    x = x ^ (x >> 31)
    return x

def hash_cap(df, max_rows):
    """
    Deterministic cap using hashing of (m/z, I_zscored).
    Uses float64 views for stable hashing, even if df stores float32.
    """
    n = len(df)
    if n <= max_rows:
        return df.reset_index(drop=True)

    mz = df["m/z"].to_numpy(np.float64).view(np.uint64)
    iz = df["I_zscored"].to_numpy(np.float64).view(np.uint64)

    if _use_xxhash:
        base = _mix64(mz * np.uint64(0x9E3779B97F4A7C15) ^ iz ^ np.uint64(SEED))
        hashes = np.empty(n, dtype=np.uint64)
        step = 200_000
        for s in range(0, n, step):
            e = min(n, s + step)
            for i in range(s, e):
                hashes[i] = xxhash.xxh64_intdigest(base[i].tobytes(), seed=SEED)
    else:
        hashes = _mix64(mz * np.uint64(0x9E3779B97F4A7C15) ^ iz ^ np.uint64(SEED))

    idx = np.argpartition(hashes, max_rows)[:max_rows]
    return df.iloc[idx].reset_index(drop=True)

def adaptive_sigma(mz, res, bin_da=BIN_DA, smooth_bins=1):
    """
    Robust sigma(m/z) using binned MAD with smoothing.
    Internally uses float64 for stability.
    """
    mz = np.asarray(mz, np.float64)
    res = np.asarray(res, np.float64)
    if mz.size == 0:
        raise ValueError("adaptive_sigma: empty input.")

    eps = np.finfo(np.float64).eps
    edges = np.arange(mz.min(), mz.max() + bin_da + eps, bin_da)

    med, _, _ = binned_statistic(mz, res,
                                 statistic=lambda v: np.nanmedian(v),
                                 bins=edges)
    idx = np.clip(np.digitize(mz, edges) - 1, 0, len(edges) - 2)
    med_clean = np.nan_to_num(med, nan=np.nan)

    mad, _, _ = binned_statistic(
        mz,
        np.abs(res - med_clean[idx]),
        statistic=lambda v: np.nanmedian(v),
        bins=edges
    )

    ser = pd.Series(mad)
    sig = (ser.interpolate(limit_direction="both")
              .rolling(smooth_bins, center=True, min_periods=1)
              .mean()
              .to_numpy())

    sig = 1.4826 * sig

    if np.isnan(sig).any():
        med_sig = np.nanmedian(sig)
        fill = med_sig if np.isfinite(med_sig) else 1.0
        sig = np.nan_to_num(sig, nan=fill)

    def lookup(a):
        a = np.asarray(a, np.float64)
        j = np.clip(np.digitize(a, edges) - 1, 0, len(sig) - 1)
        return sig[j]

    return lookup

def build_X(df, mu, sd, sig_med, sig_iqr):
    """3-feature LOF space from DataFrame, returns float32 features."""
    sd = float(sd) if (sd and np.isfinite(sd) and sd > 0) else 1.0

    sig_iqr = float(sig_iqr)
    if not np.isfinite(sig_iqr) or sig_iqr < 1e-9:
        sig_iqr = 1.0

    mz = df["m/z"].to_numpy(np.float32)
    res = df["residual"].to_numpy(np.float32)
    zs = df["z_sigma"].to_numpy(np.float32)

    return np.column_stack([
        res,
        (mz - np.float32(mu)) / np.float32(sd),
        (zs - np.float32(sig_med)) / np.float32(sig_iqr),
    ]).astype(np.float32, copy=False)

def build_X_from_arrays(mz, residual, z_sigma, mu, sd, sig_med, sig_iqr):
    """Array-based equivalent (for bootstrap); all float32."""
    mz = mz.astype(np.float32, copy=False)
    residual = residual.astype(np.float32, copy=False)
    z_sigma = z_sigma.astype(np.float32, copy=False)

    sd_eff = float(sd) if (sd and np.isfinite(sd) and sd > 0) else 1.0
    sig_iqr_eff = float(sig_iqr)
    if not np.isfinite(sig_iqr_eff) or sig_iqr_eff < 1e-9:
        sig_iqr_eff = 1.0

    return np.column_stack([
        residual,
        (mz - np.float32(mu)) / np.float32(sd_eff),
        (z_sigma - np.float32(sig_med)) / np.float32(sig_iqr_eff),
    ]).astype(np.float32, copy=False)

def predict_lof_stream(model, X_query, batch_size=BATCH_PRED):
    """Batch LOF.predict to cap memory."""
    n = X_query.shape[0]
    out = np.empty(n, dtype=bool)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out[start:end] = (model.predict(X_query[start:end]) == -1)
    return out

# --- GAM prediction in chunks with optional multiprocessing ---------------

_GAM_CTX = None

def _init_gam_worker(gam, mz):
    global _GAM_CTX
    _GAM_CTX = (gam, mz)
    threadpool_limits(1)

def _gam_worker_chunk(start_end):
    start, end = start_end
    gam, mz = _GAM_CTX
    return start, gam.predict(mz[start:end])

def gam_predict_in_chunks(gam, mz_series,
                          chunk_size=1_000_000,
                          n_cores=1):
    """
    Predict GAM baseline in chunks.

    - n_cores == 1: sequential in current process.
    - n_cores > 1: multiprocessing over chunks.
    """
    max_cores = 64
    n_cores = max(1, min(int(n_cores), max_cores, mp.cpu_count() or 1))

    mz = mz_series.to_numpy(np.float64)  # gam likely expects float64
    n = mz.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out.astype(np.float32)

    if n_cores == 1 or n <= chunk_size:
        with threadpool_limits(1):
            for start in range(0, n, chunk_size):
                end = min(n, start + chunk_size)
                out[start:end] = gam.predict(mz[start:end])
        return out.astype(np.float32)

    chunks = [(start, min(start + chunk_size, n))
              for start in range(0, n, chunk_size)]

    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context("spawn")

    with ctx.Pool(
        processes=n_cores,
        initializer=_init_gam_worker,
        initargs=(gam, mz)
    ) as pool:
        for start, y_chunk in pool.imap_unordered(_gam_worker_chunk, chunks):
            out[start:start + len(y_chunk)] = y_chunk

    return out.astype(np.float32)

# --- Bootstrap pre-binned sampler -----------------------------------------

def make_bootstrap_bins(mz_all):
    """
    Precompute per-bin index arrays once:
        bin_indices[b] = array of indices in bin b.
    """
    mz_all = np.asarray(mz_all, np.float32)
    if mz_all.size == 0:
        return [], np.array([], dtype=int), 0.0

    mz_min = float(mz_all.min())
    idx = ((mz_all - mz_min) // BIN_DA).astype(int)
    nbin = int(idx.max()) + 1

    bins = [[] for _ in range(nbin)]
    for i, b in enumerate(idx):
        bins[b].append(i)
    bin_indices = [np.asarray(b, dtype=np.int64) for b in bins]
    counts = np.array([len(b) for b in bin_indices], dtype=int)
    return bin_indices, counts, mz_min

def stratify_from_bins(bin_indices, counts, per_cap, rng_seed):
    """
    Stratified sampling using precomputed bins.
    Returns only selected indices (no N-sized mask).
    """
    rng = np.random.default_rng(rng_seed)
    keep_chunks = []
    for b, c in enumerate(counts):
        if c <= 0:
            continue
        k_cap = min(c, per_cap)
        k_min = max(int(c * MIN_FRAC), MIN_PER_BIN)
        k = min(k_cap, k_min)
        if k <= 0:
            continue
        idx_b = bin_indices[b]
        if k >= c:
            keep_chunks.append(idx_b)
        else:
            choice = rng.choice(idx_b, size=k, replace=False)
            keep_chunks.append(choice)
    if not keep_chunks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(keep_chunks)

# --- Fast plotting cache ---------------------------------------------------

_pc = None

def init_plot_cache(dfb, dfs, per_cap_plot=PER_CAP_PLOT, seed=SEED):
    global _pc

    mz_b = dfb["m/z"].to_numpy(np.float32)
    mz_s = dfs["m/z"].to_numpy(np.float32)
    if mz_b.size == 0 or mz_s.size == 0:
        raise ValueError("init_plot_cache: empty blank or sample arrays.")

    edges   = np.arange(float(min(mz_b.min(), mz_s.min())),
                        float(max(mz_b.max(), mz_s.max())) + HIST_STEP,
                        HIST_STEP, dtype=float)
    centres = (edges[:-1] + edges[1:]) / 2.0
    w       = edges[1:] - edges[:-1]

    cb_all, _ = np.histogram(mz_b, bins=edges)
    cs_all, _ = np.histogram(mz_s, bins=edges)

    mask_b = stratify_fast(mz_b, per_cap_plot, seed)
    mask_s = stratify_fast(mz_s, per_cap_plot, seed+1)

    _pc = {
        "edges": edges, "centres": centres, "w": w,
        "cb_all": cb_all, "cs_all": cs_all,
        "mask_b": mask_b, "mask_s": mask_s,
        "I_b": dfb["I_zscored"].to_numpy(np.float32),
        "I_s": dfs["I_zscored"].to_numpy(np.float32),
        "mz_b": mz_b, "mz_s": mz_s,
    }

def render_panels_fast(k, dfb, dfs, mask_fp, mask_tp, out_root):
    pc = _pc
    os.makedirs(out_root, exist_ok=True)

    cb_fp, _ = np.histogram(pc["mz_b"][mask_fp], bins=pc["edges"])
    cs_tp, _ = np.histogram(pc["mz_s"][mask_tp], bins=pc["edges"])

    cb_sum = pc["cb_all"].sum() or 1
    cs_sum = pc["cs_all"].sum() or 1

    fp_frac  = cb_fp / cb_sum
    tp_frac  = cs_tp / cs_sum
    fp_count = cb_fp
    tp_count = cs_tp

    fp_rate  = np.divide(cb_fp, pc["cb_all"],
                         out=np.zeros_like(cb_fp, float),
                         where=pc["cb_all"] > 0)
    tp_rate  = np.divide(cs_tp, pc["cs_all"],
                         out=np.zeros_like(cs_tp, float),
                         where=pc["cs_all"] > 0)

    # Visualization: Avg TP per sample file − FP(this blank)
    n_s_files = dfs["filename"].nunique() if "filename" in dfs.columns else 1
    tp_per_file = cs_tp / max(n_s_files, 1)
    diff = tp_per_file - cb_fp

    hist_dir = os.path.join(out_root, f"full_histograms/k_{k}")
    os.makedirs(hist_dir, exist_ok=True)

    fig = plt.figure(figsize=(12,16), constrained_layout=True)
    gs  = gridspec.GridSpec(4,2, figure=fig)

    ax = fig.add_subplot(gs[0,0])
    ax.bar(pc["centres"], fp_frac, pc["w"])
    ax.set_title("FP fraction/bin")

    ax = fig.add_subplot(gs[0,1])
    ax.bar(pc["centres"], tp_frac, pc["w"])
    ax.set_title("TP fraction/bin")

    ax = fig.add_subplot(gs[1,0])
    ax.bar(pc["centres"], fp_count, pc["w"])
    ax.set_yscale("log")
    ax.set_title("FP count")

    ax = fig.add_subplot(gs[1,1])
    ax.bar(pc["centres"], tp_count, pc["w"])
    ax.set_yscale("log")
    ax.set_title("TP count")

    ax = fig.add_subplot(gs[2,0])
    ax.bar(pc["centres"], fp_rate, pc["w"])
    ax.set_title("FP rate/bin")

    ax = fig.add_subplot(gs[2,1])
    ax.bar(pc["centres"], tp_rate, pc["w"])
    ax.set_title("TP rate/bin")

    ax = fig.add_subplot(gs[3,:])
    ax.bar(pc["centres"], diff, pc["w"])
    ax.axhline(0, color="grey")
    ax.set_title("Avg TP per sample file − FP (this blank)")

    fig.savefig(os.path.join(hist_dir, f"hist_k_{k}.png"), dpi=PLOT_DPI)
    plt.close(fig)

    # Scatter panels
    sel_b_in = pc["mask_b"] & ~mask_fp
    sel_b_fp = pc["mask_b"] & mask_fp
    sel_s_no = pc["mask_s"] & ~mask_tp
    sel_s_tp = pc["mask_s"] & mask_tp

    def cap(x, y, n=PER_CAP_PLOT, rng=GLOBAL_RNG):
        m = len(x)
        if m <= n:
            return x, y
        idx = rng.choice(m, n, replace=False)
        return x[idx], y[idx]

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(8,12), sharex=True, constrained_layout=True
    )

    xb, yb = cap(pc["mz_b"][sel_b_in], pc["I_b"][sel_b_in])
    ax1.scatter(xb, yb, s=2, alpha=0.3, label="blank inliers", rasterized=True)
    xb, yb = cap(pc["mz_b"][sel_b_fp], pc["I_b"][sel_b_fp])
    ax1.scatter(xb, yb, s=10, alpha=0.8, label="blank FP", rasterized=True)
    ax1.set_ylabel("I_zscored", fontsize=16)
    ax1.legend(fontsize=12)

    xs, ys = cap(pc["mz_s"][sel_s_no], pc["I_s"][sel_s_no])
    ax2.scatter(xs, ys, s=2, alpha=0.3, label="sample noise", rasterized=True)
    xs, ys = cap(pc["mz_s"][sel_s_tp], pc["I_s"][sel_s_tp])
    ax2.scatter(xs, ys, s=10, alpha=0.8, label="sample TP", rasterized=True)
    ax2.set_ylabel("I_zscored", fontsize=16)
    ax2.legend(fontsize=12)

    xs, ys = cap(pc["mz_s"][sel_s_no], pc["I_s"][sel_s_no])
    ax3.scatter(xs, ys, s=4, alpha=0.5, label="sample noise", rasterized=True)
    xs, ys = cap(pc["mz_s"][sel_s_tp], pc["I_s"][sel_s_tp])
    ax3.scatter(xs, ys, s=10, alpha=0.8, label="sample TP", rasterized=True)
    ax3.set_xlabel("m/z", fontsize=16)
    ax3.set_ylabel("I_zscored", fontsize=16)
    ax3.set_ylim(-5,50)
    ax3.legend(fontsize=12)

    fig.savefig(os.path.join(hist_dir, f"scatter_k_{k}.png"), dpi=PLOT_DPI)
    plt.close(fig)

# --- Per-file plots --------------------------------------------------------

def render_per_file_outputs(k, dfb, dfs, mask_fp_full, mask_tp_full, out_root):
    pc = _pc
    edges   = pc["edges"]
    centres = pc["centres"]
    width   = pc["w"]

    out_dir = os.path.join(out_root, "per_file", f"k_{k}")
    os.makedirs(out_dir, exist_ok=True)

    # Samples: TP per file
    for fname, df_file in dfs.groupby("filename", sort=False):
        safe = _safe_name(fname)
        idx  = df_file.index.to_numpy()
        sel_tp = mask_tp_full[idx]
        tp_total = int(sel_tp.sum())

        tp_mz = df_file.loc[sel_tp, "m/z"].to_numpy()
        tp_counts, _ = np.histogram(tp_mz, bins=edges)

        fig = plt.figure(figsize=(10,4), constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.bar(centres, tp_counts, width)
        ax.set_ylabel("TP count")
        ax.set_xlabel("m/z")
        ax.set_title(f"TP histogram — {safe} (k={k}, TP total={tp_total:,})")
        fig.savefig(os.path.join(out_dir, f"hist_k_{safe}_{k}_optimal.png"), dpi=PLOT_DPI)
        plt.close(fig)

        sel_no  = ~sel_tp
        mzz     = df_file["m/z"].to_numpy()
        Izz     = df_file["I_zscored"].to_numpy()

        def cap(x, y, n=PER_CAP_PLOT, rng=GLOBAL_RNG):
            m = len(x)
            if m <= n: return x, y
            ii = rng.choice(m, n, replace=False)
            return x[ii], y[ii]

        xs, ys = cap(mzz[sel_no], Izz[sel_no])
        xt, yt = cap(mzz[sel_tp], Izz[sel_tp])

        fig = plt.figure(figsize=(8,6), constrained_layout=True)
        ax  = fig.add_subplot(111)
        if len(xs): ax.scatter(xs, ys, s=3, alpha=0.35, label="noise", rasterized=True)
        if len(xt): ax.scatter(xt, yt, s=10, alpha=0.85, label="TP", rasterized=True)
        ax.set_xlabel("m/z"); ax.set_ylabel("I_zscored")
        ax.set_title(f"{safe} — sample (k={k}, TP total={tp_total:,})")
        ax.set_ylim(-5, 50); ax.legend()
        fig.savefig(os.path.join(out_dir, f"scatter_k_{safe}_{k}_optimal.png"), dpi=PLOT_DPI)
        plt.close(fig)

    # Blanks: FP per file
    for fname, df_file in dfb.groupby("filename", sort=False):
        safe = _safe_name(fname)
        idx  = df_file.index.to_numpy()
        sel_fp = mask_fp_full[idx]

        fp_mz = df_file.loc[sel_fp, "m/z"].to_numpy()
        fp_counts, _ = np.histogram(fp_mz, bins=edges)

        fig = plt.figure(figsize=(10,4), constrained_layout=True)
        ax = fig.add_subplot(111)
        ax.bar(centres, fp_counts, width)
        ax.set_ylabel("FP count")
        ax.set_xlabel("m/z")
        ax.set_title(f"FP histogram — {safe} (k={k})")
        fig.savefig(os.path.join(out_dir, f"hist_k_{safe}_{k}_optimal.png"), dpi=PLOT_DPI)
        plt.close(fig)

        sel_in  = ~sel_fp
        mzz     = df_file["m/z"].to_numpy()
        Izz     = df_file["I_zscored"].to_numpy()

        def cap(x, y, n=PER_CAP_PLOT, rng=GLOBAL_RNG):
            m = len(x)
            if m <= n: return x, y
            ii = rng.choice(m, n, replace=False)
            return x[ii], y[ii]

        xi, yi = cap(mzz[sel_in], Izz[sel_in])
        xf, yf = cap(mzz[sel_fp], Izz[sel_fp])

        fig = plt.figure(figsize=(8,6), constrained_layout=True)
        ax  = fig.add_subplot(111)
        if len(xi): ax.scatter(xi, yi, s=3, alpha=0.35, label="inlier", rasterized=True)
        if len(xf): ax.scatter(xf, yf, s=10, alpha=0.85, label="FP", rasterized=True)
        ax.set_xlabel("m/z"); ax.set_ylabel("I_zscored")
        ax.set_title(f"{safe} — blank (k={k})")
        ax.set_ylim(-5, 50); ax.legend()
        fig.savefig(os.path.join(out_dir, f"scatter_k_{safe}_{k}_optimal.png"), dpi=PLOT_DPI)
        plt.close(fig)

# ---------------------- IO Helpers ----------------------------------------

def _coerce_float32_col(df, col):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

def _read_one_csv(p, kind):
    try:
        df = pd.read_csv(p, low_memory=False)
    except Exception:
        df = pd.read_csv(p, low_memory=False, engine="pyarrow")
    df.columns = df.columns.str.strip().str.replace(" ", "", regex=False)
    df["filename"] = os.path.basename(p)
    df["kind"]     = kind
    # Try to coerce m/z early
    if "m/z" in df.columns:
        _coerce_float32_col(df, "m/z")
    return df

def _read_many_with_tag(paths, kind, n_jobs=1):
    if not paths:
        raise ValueError(f"No CSVs found for {kind}.")
    max_procs = mp.cpu_count() or 1
    n_jobs = max(1, min(int(n_jobs), len(paths), max_procs))
    if n_jobs == 1 or len(paths) == 1:
        frames = [_read_one_csv(p, kind) for p in paths]
    else:
        frames = Parallel(n_jobs=n_jobs)(
            delayed(_read_one_csv)(p, kind) for p in paths
        )
    df = pd.concat(frames, ignore_index=True)
    return df

def _get_sample_csv_paths():
    paths = sorted(glob(os.path.join(SAMPLE_DIR, SAMPLE_PATTERN)))
    if not paths:
        raise ValueError(f"No sample CSVs found in {SAMPLE_DIR!r} with pattern {SAMPLE_PATTERN!r}")
    return paths

def _get_blank_csv_paths():
    paths = sorted(glob(os.path.join(BLANK_DIR, BLANK_PATTERN)))
    if not paths:
        raise ValueError(f"No blank CSVs found in {BLANK_DIR!r} with pattern {BLANK_PATTERN!r}")
    return paths

# ---------------------- One full run for a given blank --------------------

def run_for_blank(blank_path, dfs_all, start_time):
    def msg(s):
        log.info(f"[{time()-start_time:6.1f}s] {s}")

    blank_name = os.path.basename(blank_path)
    blank_safe = _safe_name(blank_name)
    out_dir = os.path.join(OUT_DIR_ROOT, blank_safe)
    os.makedirs(out_dir, exist_ok=True)

    msg(f"--- Blank: {blank_name} -> output: {out_dir} ---")

    dfs = dfs_all  # shared samples

    # Read this blank
    dfb = _read_many_with_tag([blank_path], kind="blank", n_jobs=1)

    # Normalize blank
    dfb["I_zscored"], _ = data_normalize(dfb)
    _coerce_float32_col(dfb, "I_zscored")
    _coerce_float32_col(dfb, "m/z")

    required = {"m/z", "I_zscored", "filename"}
    if required - set(dfb.columns):
        raise ValueError(f"Blank {blank_name} missing required columns: {required - set(dfb.columns)}")
    if len(dfb) == 0:
        raise ValueError(f"Blank {blank_name} is empty.")
    if len(dfs) == 0:
        raise ValueError("Sample frames are empty.")

    # Fit GAM on this blank
    msg("Fitting blank GAM …")
    gam = calculate_gams_blank(dfb,)

    # Apply GAM (chunked) and compute residuals (float32)
    msg(f"Applying GAM (chunked predict, cores={GAM_PRED_N_CORES}) …")
    base_b = gam_predict_in_chunks(gam, dfb["m/z"], n_cores=GAM_PRED_N_CORES)
    dfb["baseline"] = base_b.astype(np.float32)
    dfb["residual"] = (dfb["I_zscored"] - dfb["baseline"]).astype(np.float32)

    base_s = gam_predict_in_chunks(gam, dfs["m/z"], n_cores=GAM_PRED_N_CORES)
    dfs["baseline"] = base_s.astype(np.float32)
    dfs["residual"] = (dfs["I_zscored"] - dfs["baseline"]).astype(np.float32)

    # Adaptive σ from blank residuals
    msg("Computing adaptive σ …")
    sig_fn = adaptive_sigma(dfb["m/z"].to_numpy(np.float64),
                            dfb["residual"].to_numpy(np.float64))
    dfb["z_sigma"] = np.maximum(
        sig_fn(dfb["m/z"].to_numpy(np.float64)).astype(np.float32),
        SIGMA_FLOOR
    ).astype(np.float32)
    dfs["z_sigma"] = np.maximum(
        sig_fn(dfs["m/z"].to_numpy(np.float64)).astype(np.float32),
        SIGMA_FLOOR
    ).astype(np.float32)

    # Build features and training sets
    msg("Building features …")
    mu      = float(dfb["m/z"].astype(np.float64).mean())
    sd      = float(dfb["m/z"].astype(np.float64).std(ddof=1))
    sig_med = float(np.median(dfb["z_sigma"].astype(np.float64)))
    q75     = float(np.quantile(dfb["z_sigma"].astype(np.float64), 0.75))
    q25     = float(np.quantile(dfb["z_sigma"].astype(np.float64), 0.25))
    sig_iqr = max(q75 - q25, 1.0)

    dfb_sub  = dfb.reset_index(drop=True)
    df_train = hash_cap(dfb_sub, MAX_TRAIN)
    X_train  = build_X(df_train, mu, sd, sig_med, sig_iqr)
    X_blank  = build_X(dfb_sub,  mu, sd, sig_med, sig_iqr)

    # Validate ks
    valid_ks = np.array([k for k in NEIGHBOURS
                         if (k < len(X_train) - 1) and (k >= 5)], dtype=int)
    if len(valid_ks) == 0:
        raise ValueError(f"No valid k values for blank {blank_name}.")
    if len(valid_ks) != len(NEIGHBOURS):
        msg(f"Adjusted NEIGHBOURS from {list(NEIGHBOURS)} to {list(valid_ks)}")
    ks = valid_ks

    algo = "brute" if len(X_train) > 1_000_000 else "auto"

    # Train LOF models (parallel over k)
    msg("Training LOF models …")
    def train_and_fp(k):
        model = LocalOutlierFactor(
            n_neighbors=k,
            novelty=True,
            contamination="auto",
            algorithm=algo,
            n_jobs=1,
        ).fit(X_train)
        fp_mask = predict_lof_stream(model, X_blank, batch_size=BATCH_PRED)
        return k, model, int(fp_mask.sum())

    with parallel_backend("loky"):
        train_out = Parallel(
            n_jobs=min(len(ks), mp.cpu_count() or 1)
        )(delayed(train_and_fp)(k) for k in sorted(ks))

    train_out.sort(key=lambda x: x[0])
    ks, models, fp_counts = zip(*train_out)
    ks = np.array(ks, dtype=int)
    fp_counts = np.array(fp_counts, dtype=int)
    n_blank = len(dfb_sub)

    # --------------------- Bootstrapping TP_rate - FP_rate ------------------
    msg("Preparing pre-binned structures for bootstrap …")
    mz_all   = dfs["m/z"].to_numpy(np.float32)
    res_all  = dfs["residual"].to_numpy(np.float32)
    zsig_all = dfs["z_sigma"].to_numpy(np.float32)

    bin_indices, bin_counts, _ = make_bootstrap_bins(mz_all)

    if len(bin_counts) == 0 or n_blank == 0:
        msg("No data for bootstrap; using zeros for TP_rate - FP_rate.")
        mean_diff = np.zeros_like(ks, dtype=float)
        std_diff = np.zeros_like(ks, dtype=float)
        best_idx = 0
        best_k = int(ks[best_idx])
        best_lof = models[best_idx]
    else:
        max_threads = min(
            int(BOOTSTRAP_N_JOBS),
            BOOTSTRAP_MAX_THREADS,
            BOOTSTRAPS,
            mp.cpu_count() or 1,
        )
        if max_threads < 1:
            max_threads = 1
        msg(f"Bootstrapping TP_rate - FP_rate with threading (n_jobs={max_threads}) …")

        def bootstrap_diff(b):
            with threadpool_limits(1):
                seed_b = SEED + b
                sel_idx = stratify_from_bins(bin_indices, bin_counts,
                                             CAP_SAMPLE, seed_b)
                n_samp = sel_idx.size
                if n_samp == 0:
                    return [0.0 for _ in ks]

                X_samp = build_X_from_arrays(
                    mz_all[sel_idx],
                    res_all[sel_idx],
                    zsig_all[sel_idx],
                    mu, sd, sig_med, sig_iqr
                )

                scores = []
                for i in range(len(ks)):
                    m  = models[i]
                    fp = int(fp_counts[i])

                    tp_mask = predict_lof_stream(m, X_samp, batch_size=BATCH_PRED)
                    tp = int(tp_mask.sum())

                    tp_rate = tp / float(n_samp)
                    fp_rate = fp / float(n_blank)
                    scores.append(tp_rate - fp_rate)

                return scores

        boot_out = Parallel(
            n_jobs=max_threads,
            backend="threading"
        )(delayed(bootstrap_diff)(b) for b in range(BOOTSTRAPS))

        all_diff  = np.array(boot_out, dtype=np.float64)   # B × K
        mean_diff = all_diff.mean(axis=0)
        std_diff  = all_diff.std(axis=0)

        best_idx = int(np.argmax(mean_diff))
        best_k   = int(ks[best_idx])
        best_lof = models[best_idx]

    msg(f"Selected best k = {best_k} for blank {blank_name} (by TP_rate - FP_rate)")

    # Sweep plot
    msg("Plotting TP_rate - FP_rate sweep …")
    plt.figure(figsize=(6,4))
    plt.errorbar(ks, mean_diff, yerr=std_diff, fmt="o-")
    plt.axvline(best_k, ls="--", color="grey")
    plt.xlabel("k")
    plt.ylabel("mean(TP_rate - FP_rate)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "TPminusFP_sweep.pdf"))
    plt.close()

    # Final predictions
    best_lof.n_jobs = -1
    msg("Predicting final outliers (batched) …")
    mask_fp_full = predict_lof_stream(best_lof, X_blank, batch_size=BATCH_PRED)

    X_full_samp  = build_X(dfs, mu, sd, sig_med, sig_iqr)
    mask_tp_full = predict_lof_stream(best_lof, X_full_samp, batch_size=BATCH_PRED)

    # Plots
    msg("Initializing fast plot cache …")
    init_plot_cache(dfb_sub, dfs, per_cap_plot=PER_CAP_PLOT, seed=SEED)

    msg("Rendering global diagnostics …")
    render_panels_fast(best_k, dfb_sub, dfs,
                       mask_fp_full, mask_tp_full, out_root=out_dir)

    msg("Rendering per-file outputs …")
    render_per_file_outputs(best_k, dfb_sub, dfs,
                            mask_fp_full, mask_tp_full, out_root=out_dir)

    # Summary
    summary = {
        "blank_file": blank_path,
        "blank_name": blank_name,
        "best_k": best_k,
        "neighbours": list(map(int, ks)),
        "mean_diff_TPrate_minus_FPrate": mean_diff.tolist(),
        "std_diff_TPrate_minus_FPrate": std_diff.tolist(),
        "counts": {
            "blank_total": int(len(dfb_sub)),
            "sample_total": int(len(dfs)),
            "fp_total_best_k": int(mask_fp_full.sum()),
            "tp_total_best_k": int(mask_tp_full.sum()),
        },
        "config": dict(
            BIN_DA=BIN_DA,
            CAP_SAMPLE=CAP_SAMPLE,
            MIN_FRAC=MIN_FRAC,
            MIN_PER_BIN=MIN_PER_BIN,
            BOOTSTRAPS=BOOTSTRAPS,
            BOOTSTRAP_N_JOBS=BOOTSTRAP_N_JOBS,
            BOOTSTRAP_MAX_THREADS=BOOTSTRAP_MAX_THREADS,
            SAMPLE_READ_N_JOBS=SAMPLE_READ_N_JOBS,
            GAM_PRED_N_CORES=GAM_PRED_N_CORES,
            MAX_TRAIN=MAX_TRAIN,
            SEED=SEED,
            SIGMA_FLOOR=SIGMA_FLOOR,
            BATCH_PRED=BATCH_PRED,
            HIST_STEP=HIST_STEP,
            PLOT_DPI=PLOT_DPI,
        ),
        "outputs": {
            "global_panels_dir": os.path.join(out_dir, f"full_histograms/k_{best_k}"),
            "per_file_dir": os.path.join(out_dir, "per_file", f"k_{best_k}"),
            "sweep_pdf": os.path.join(out_dir, "TPminusFP_sweep.pdf"),
        }
    }

    with open(os.path.join(out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    msg(f"✓ Done for blank {blank_name}")
    msg(f"Global panels: {summary['outputs']['global_panels_dir']}")
    msg(f"Per-file images: {summary['outputs']['per_file_dir']}")
    msg(f"Summary: {os.path.join(out_dir, 'run_summary.json')}")

# ---------------------- Main ----------------------------------------------

def main():
    start = time()
    def msg(s):
        log.info(f"[{time()-start:6.1f}s] {s}")

    msg("Collecting sample CSVs …")
    sample_paths = _get_sample_csv_paths()
    msg(f"Found {len(sample_paths)} sample files.")

    msg(f"Reading & normalizing sample CSVs in parallel (n_jobs={SAMPLE_READ_N_JOBS}) …")
    dfs_all = _read_many_with_tag(sample_paths, kind="sample",
                                  n_jobs=SAMPLE_READ_N_JOBS)
    # Normalize once globally for samples
    dfs_all["I_zscored"], _ = data_normalize(dfs_all)
    _coerce_float32_col(dfs_all, "I_zscored")
    _coerce_float32_col(dfs_all, "m/z")

    msg("Collecting blank CSVs …")
    blank_paths = _get_blank_csv_paths()
    msg(f"Found {len(blank_paths)} blank files.")

    for bp in blank_paths:
        run_for_blank(bp, dfs_all, start_time=start)

    msg("All blanks processed.")

if __name__ == "__main__":
    main()
