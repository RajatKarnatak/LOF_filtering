# --- compute_fp_tp: file-agnostic + m/z-stratified bootstrap (same signature) ---
import os
import re
from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Routines.MDL.calculate_mdl import calculate_gams_blank, calculate_mdl_limits

def compute_fp_tp(
    final_filtered_dfs: dict[str, pd.DataFrame],
    dfb: pd.DataFrame,
    filenames: list[str],
    mdl_levels: list[int],
):
    """
    Per-file average TP and (Avg TP - FP) per MDL level.

    Inputs
    ------
    final_filtered_dfs : dict[str, DataFrame]
        Must contain keys like "mdl_1", "mdl_2", ... where each DF already
        holds rows that passed that MDL (I > MDL) and includes a 'filename' column.
    dfb : DataFrame
        Blank dataframe (single blank) used to compute FP per MDL level.
    filenames : list[str]
        List of sample filenames to average over. Files missing at a level
        contribute zero to the average.
    mdl_levels : list[int]
        MDL levels to process (e.g., [1,2,3,...]).

    Returns
    -------
    avg_tp_minus_fp : list[float]
        For each MDL level: (mean TP across files) - FP_from_blank.
    avg_tp : list[float]
        For each MDL level: mean TP across files.
    """

    # --- 1) FP from the single blank per MDL level (using corrected MDL limits) ---
    gam_blank = calculate_gams_blank(dfb)
    blank_z, _, mdl_limits_blank = calculate_mdl_limits(dfb, dfb, mdl_levels, gam_blank)
    blank_z = np.asarray(blank_z, float).ravel()
    mdl_limits_blank = [np.asarray(th, float).ravel() for th in mdl_limits_blank]

    FP_per_level = []
    for i, level in enumerate(mdl_levels):
        thr = mdl_limits_blank[i]
        # Safety: ensure alignment
        if thr.shape[0] != blank_z.shape[0]:
            raise ValueError(
                f"[compute_fp_tp] Blank threshold length mismatch at MDL {level}: "
                f"{thr.shape[0]} vs {blank_z.shape[0]}"
            )
        FP_per_level.append(float((blank_z > thr).sum()))

    # --- 2) Per-file TP counts from already-filtered frames, then average over files ---
    avg_tp = []
    for level in mdl_levels:
        key = f"mdl_{level}"
        if key not in final_filtered_dfs or not isinstance(final_filtered_dfs[key], pd.DataFrame):
            # No data at this level → all zeros across files
            avg_tp.append(0.0)
            continue

        df_lvl = final_filtered_dfs[key]
        if df_lvl.empty or "filename" not in df_lvl.columns:
            avg_tp.append(0.0)
            continue

        # Count per file (0 for files not present in df_lvl)
        counts = []
        for fn in filenames:
            counts.append(int((df_lvl["filename"] == fn).sum()))
        avg_tp.append(float(np.mean(counts) if len(counts) > 0 else 0.0))

    # --- 3) Average TP - FP (FP is the same for all files) ---
    avg_tp_minus_fp = [tp - fp for tp, fp in zip(avg_tp, FP_per_level)]

    return avg_tp_minus_fp, avg_tp, FP_per_level

import matplotlib.pyplot as plt
import numpy as np

def plot_fp_tp(
    mdl_levels: list[int],
    FP: list[float],
    FPbyTP: list[float],   # now interpreted as Avg TP - FP
    TP: list[float],       # now interpreted as Avg TP
    mdl_values_from_slider: list[int],
):
    """
    Plot per-MDL:
      - Left Y: Average TP - FP   (we pass it in via FPbyTP arg to keep call sites unchanged)
      - Right Y: Average TP
    """
    x = np.array(mdl_levels, dtype=float)
    y_diff = np.array(FPbyTP, dtype=float)  # Avg TP - FP
    y_tp   = np.array(TP, dtype=float)      # Avg TP
    y_fp   = np.array(FP, dtype=float)      # Avg FP

    fig, ax1 = plt.subplots(figsize=(7, 3.5))

    # Left axis: Avg TP - FP
    ax1.plot(x, y_diff, marker="o", color='blue', label="Avg(SP) − FP")
    ax1.set_yscale('log')
    ax1.set_xlabel("MDL level", fontsize=12)
    ax1.set_ylabel("TP = Avg(SP) − FP", color='blue', fontsize=12)
    ax1.tick_params(axis="y", colors='blue')
#    ax1.legend()

    # Vertical markers for slider MDLs
    if len(mdl_levels) > 0:
        mx = float(np.max(mdl_levels))
        for m in mdl_values_from_slider:
            a = (m / mx) if mx > 0 else 0.7
            lw = 1 + (m / mx) * 2 if mx > 0 else 1.5
            ax1.axvline(m, color="black", linestyle="--", alpha=a, linewidth=lw, label=f"MDL {m}")

    # Right axis: Avg TP
    ax2 = ax1.twinx()
    ax2.plot(x, y_tp, marker="s", color="red", label="Avg(SP)")
    ax2.plot(x, y_fp, marker="o", color="orange", label="FP")
    ax2.set_ylabel("Avg(SP), FP (orange)", color="red", fontsize=12)
    ax2.set_yscale('log')
    ax2.tick_params(axis="y", colors="red")
#    ax2.legend()
    plt.tight_layout()
    return fig

def save_tp_histograms_per_file(
    final_filtered_dfs: Dict[str, pd.DataFrame],
    mdl_levels: List[int],
    filenames: List[str],
    output_mdl_dir: str,
    *,
    filename_col: str = "filename",
    hist_col: str = "m/z",                     # which column to histogram (default: m/z)
    bins: Union[int, List[float], np.ndarray] = 100,
    shared_bins: bool = True,                  # use the same bin edges across files for a given MDL
    coerce_basename: bool = True,              # normalize filenames like /path/A.csv -> A.csv
    strip_filenames: bool = True,
    figsize: Tuple[float, float] = (7, 4),
    dpi: int = 150,
) -> Dict[int, Dict[str, str]]:
    """
    Create per-file histograms of true positives for each MDL level.

    Parameters
    ----------
    final_filtered_dfs : dict
        Keys like "mdl_1", "mdl_2", ... each a DataFrame of TPs (must include `filename_col` and the column to histogram).
    mdl_levels : list[int]
        MDL levels to process (e.g., [1,2,3]).
    filenames : list[str]
        List of sample file names to generate plots for (files with 0 TPs still get an empty histogram).
    output_mdl_dir : str
        Path to the **MDL folder** (the function creates "histograms/MDL_<level>/" under this).
    filename_col : str
        Column name that holds file identifiers in the dataframes.
    hist_col : str
        Which column to histogram (default "m/z"; fallback to "I" if missing; otherwise first numeric column).
    bins : int | list | np.ndarray
        Histogram bins or bin edges; if shared_bins=True, edges are computed once per MDL level from all TPs of that level.
    shared_bins : bool
        If True, compute common bin edges per MDL level for fair comparison across files.
    coerce_basename : bool
        Use os.path.basename on filenames for matching and file naming.
    strip_filenames : bool
        Strip whitespace around filenames.
    figsize : (w,h)
        Matplotlib figure size.
    dpi : int
        PNG resolution.

    Returns
    -------
    out_map : dict[level -> dict[filename -> saved_path]]
    """
    # ---- helpers ----
    def _norm_name(s: str) -> str:
        s2 = str(s)
        if strip_filenames: s2 = s2.strip()
        if coerce_basename: s2 = os.path.basename(s2)
        return s2

    def _sanitize_for_path(s: str) -> str:
        # keep alnum, dash, underscore, dot; replace others with '_'
        return re.sub(r"[^A-Za-z0-9._-]+", "_", s)

    def _ensure_hist_col(df: pd.DataFrame) -> str:
        # pick a sensible column if requested one is missing
        if hist_col in df.columns:
            return hist_col
        if "I" in df.columns:
            return "I"
        # else first numeric column
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
        # fallback: just return hist_col (will likely lead to empty plots)
        return hist_col

    # ---- setup base dirs ----
    if not isinstance(output_mdl_dir, str) or not output_mdl_dir:
        raise ValueError("`output_mdl_dir` must be a valid path to your MDL folder.")
    os.makedirs(output_mdl_dir, exist_ok=True)
    base_hist_dir = os.path.join(output_mdl_dir, "histograms")
    os.makedirs(base_hist_dir, exist_ok=True)

    # normalize the input filenames for matching & naming
    filenames_norm = [_norm_name(f) for f in (filenames or [])]

    out_map: Dict[int, Dict[str, str]] = {}

    # ---- iterate MDL levels ----
    for level in mdl_levels:
        key = f"mdl_{level}"
        df_lvl = final_filtered_dfs.get(key)
        level_dir = os.path.join(base_hist_dir, f"MDL_{level}")
        os.makedirs(level_dir, exist_ok=True)

        out_map[level] = {}

        # empty / missing dataframe -> still emit empty plots for each file
        if not isinstance(df_lvl, pd.DataFrame) or df_lvl.empty:
            for fn in filenames_norm:
                out_path = os.path.join(level_dir, f"hist_{_sanitize_for_path(fn)}.png")
                fig, ax = plt.subplots(figsize=figsize)
                ax.set_title(f"MDL {level} — {fn} (0 TPs)")
                ax.set_xlabel(hist_col)
                ax.set_ylabel("Count of true peaks")
                # empty histogram
                ax.hist([], bins=bins)
                fig.tight_layout()
                fig.savefig(out_path, dpi=dpi)
                plt.close(fig)
                out_map[level][fn] = out_path
            continue

        if filename_col not in df_lvl.columns:
            # cannot split per file; produce a single combined histogram per provided name
            chosen_col = _ensure_hist_col(df_lvl)
            data_all = pd.to_numeric(df_lvl[chosen_col], errors="coerce").dropna().to_numpy()
            # shared edges trivial here
            edges = np.histogram_bin_edges(data_all, bins=bins) if shared_bins else bins
            for fn in filenames_norm or ["combined"]:
                out_path = os.path.join(level_dir, f"hist_{_sanitize_for_path(fn)}.png")
                fig, ax = plt.subplots(figsize=figsize)
                ax.hist(data_all, bins=edges, edgecolor="black", linewidth=0.5)
                ax.set_title(f"MDL {level} — {fn} (combined; {len(data_all)} TPs)")
                ax.set_xlabel(chosen_col)
                ax.set_ylabel("Count of true peaks")
                fig.tight_layout()
                fig.savefig(out_path, dpi=dpi)
                plt.close(fig)
                out_map[level][fn] = out_path
            continue

        # normalize filename column for matching
        col = df_lvl[filename_col].astype(str)
        if strip_filenames: col = col.str.strip()
        if coerce_basename: col = col.apply(os.path.basename)
        df_lvl = df_lvl.assign(__fname_norm=col)

        chosen_col = _ensure_hist_col(df_lvl)
        vals_all = pd.to_numeric(df_lvl[chosen_col], errors="coerce").dropna().to_numpy()

        # compute shared bin edges per level if requested
        if shared_bins and vals_all.size > 0:
            edges = np.histogram_bin_edges(vals_all, bins=bins)
        else:
            edges = bins

        # if filenames list is empty, derive observed filenames (sorted) for this level
        files_to_plot = filenames_norm or sorted(df_lvl["__fname_norm"].dropna().unique().tolist())

        for fn in files_to_plot:
            df_file = df_lvl.loc[df_lvl["__fname_norm"] == fn]
            vals = pd.to_numeric(df_file[chosen_col], errors="coerce").dropna().to_numpy()

            out_path = os.path.join(level_dir, f"hist_{_sanitize_for_path(fn)}.png")
            fig, ax = plt.subplots(figsize=figsize)
            ax.hist(vals, bins=edges, edgecolor="black", linewidth=0.5)
            ax.set_title(f"MDL {level} — {fn} ({len(vals)} TPs)")
            ax.set_xlabel(chosen_col)
            ax.set_ylabel("Count of true peaks")
            fig.tight_layout()
            fig.savefig(out_path, dpi=dpi)
            plt.close(fig)

            out_map[level][fn] = out_path

    return out_map


