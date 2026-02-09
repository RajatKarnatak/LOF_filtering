# --- compute_fp_tp: file-agnostic + m/z-stratified bootstrap (same signature) ---
import os
import re
from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Routines.MDL.calculate_mdl import calculate_gams_blank, calculate_mdl_limits

# Maximum number of sample files to use for FP/TP statistics.
# If there are fewer, we use all. If more, we downselect deterministically.
MAX_FILES_FOR_FP_TP = 20


def _select_fp_tp_files(
    filenames: List[str],
    max_files: int = MAX_FILES_FOR_FP_TP,
) -> List[str]:
    """
    Deterministically select a subset of filenames for FP/TP calculations.

    - If len(filenames) <= max_files: return all.
    - Else:
        * sort filenames
        * pick max_files indices spaced across the sorted list

    This keeps results reproducible and representative without scanning all files.
    """
    if not filenames:
        return []

    if len(filenames) <= max_files:
        return list(filenames)

    filenames_sorted = sorted(filenames)
    # Evenly spaced indices over [0, len-1]
    idx = np.linspace(0, len(filenames_sorted) - 1, max_files, dtype=int)
    idx = sorted(set(idx.tolist()))
    subset = [filenames_sorted[i] for i in idx]

    # Optional: small notice once (safe in CLI / log contexts; remove if too verbose)
    print(
        f"[compute_fp_tp] Using subset of {len(subset)}/{len(filenames)} files for FP/TP: "
        + ", ".join(subset),
        flush=True,
    )

    return subset

def select_fp_tp_files(filenames: List[str], max_files: int = MAX_FILES_FOR_FP_TP) -> List[str]:
    """
    Public wrapper around _select_fp_tp_files.
    Safe to import from external scripts.
    """
    return _select_fp_tp_files(filenames, max_files)

def compute_fp_tp(
    final_filtered_dfs: Dict[str, pd.DataFrame],
    dfb: pd.DataFrame,
    filenames: List[str],
    mdl_levels: List[int],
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
        List of sample filenames. **Note**: if there are more than
        MAX_FILES_FOR_FP_TP, a deterministic subset of size MAX_FILES_FOR_FP_TP
        is used internally to compute the averages.
    mdl_levels : list[int]
        MDL levels to process (e.g., [1,2,3,...]).

    Returns
    -------
    avg_tp_minus_fp : list[float]
        For each MDL level: (mean TP across selected files) - FP_from_blank.
    avg_tp : list[float]
        For each MDL level: mean TP across selected files.
    FP_per_level : list[float]
        For each MDL level: FP_from_blank (same for all files).
    """

    # --- 1) FP from the single blank per MDL level (using corrected MDL limits) ---
    gam_blank = calculate_gams_blank(dfb)
    blank_z, _, mdl_limits_blank = calculate_mdl_limits(dfb, dfb, mdl_levels, gam_blank)
    blank_z = np.asarray(blank_z, float).ravel()
    mdl_limits_blank = [np.asarray(th, float).ravel() for th in mdl_limits_blank]

    FP_per_level: List[float] = []
    for i, level in enumerate(mdl_levels):
        thr = mdl_limits_blank[i]
        if thr.shape[0] != blank_z.shape[0]:
            raise ValueError(
                f"[compute_fp_tp] Blank threshold length mismatch at MDL {level}: "
                f"{thr.shape[0]} vs {blank_z.shape[0]}"
            )
        FP_per_level.append(float((blank_z > thr).sum()))

    # --- 2) Select subset of filenames for TP averaging (for speed & robustness) ---
    used_filenames = _select_fp_tp_files(filenames)

    # --- 3) Per-level average TP over selected files ---
    avg_tp: List[float] = []
    for level in mdl_levels:
        key = f"mdl_{level}"
        df_lvl = final_filtered_dfs.get(key)

        if not isinstance(df_lvl, pd.DataFrame) or df_lvl.empty:
            avg_tp.append(0.0)
            continue

        if "filename" not in df_lvl.columns:
            avg_tp.append(0.0)
            continue

        # Count TPs per selected file (0 if filename absent)
        counts = []
        for fn in used_filenames:
            counts.append(int((df_lvl["filename"] == fn).sum()))

        avg_tp.append(float(np.mean(counts) if counts else 0.0))

    # --- 4) Average TP - FP ---
    avg_tp_minus_fp = [tp - fp for tp, fp in zip(avg_tp, FP_per_level)]

    return avg_tp_minus_fp, avg_tp, FP_per_level


# ================== PLOTTING & HISTOGRAM HELPERS (unchanged API) ==================

def plot_fp_tp(
    mdl_levels: List[int],
    FP: List[float],
    FPbyTP: List[float],   # interpreted as Avg TP - FP
    TP: List[float],       # interpreted as Avg TP
    mdl_values_from_slider: List[int],
):
    """
    Plot per-MDL:
      - Left Y: Average TP - FP
      - Right Y: Average TP and FP
    """
    x = np.array(mdl_levels, dtype=float)
    y_diff = np.array(FPbyTP, dtype=float)  # Avg TP - FP
    y_tp   = np.array(TP, dtype=float)      # Avg TP
    y_fp   = np.array(FP, dtype=float)      # FP from blank

    fig, ax1 = plt.subplots(figsize=(7, 3.5))

    # Left axis: Avg TP - FP
    ax1.plot(x, y_diff, marker="o", color="blue", label="Avg(SP) − FP")
    ax1.set_yscale("log")
    ax1.set_xlabel("MDL level", fontsize=12)
    ax1.set_ylabel("TP = Avg(SP) − FP", color="blue", fontsize=12)
    ax1.tick_params(axis="y", colors="blue")

    # Vertical markers for chosen MDLs
    if len(mdl_levels) > 0:
        mx = float(np.max(mdl_levels))
        for m in mdl_values_from_slider:
            a = (m / mx) if mx > 0 else 0.7
            lw = 1 + (m / mx) * 2 if mx > 0 else 1.5
            ax1.axvline(m, color="black", linestyle="--", alpha=a, linewidth=lw)

    # Right axis: Avg TP + FP
    ax2 = ax1.twinx()
    ax2.plot(x, y_tp, marker="s", color="red", label="Avg(SP)")
    ax2.plot(x, y_fp, marker="o", color="orange", label="FP")
    ax2.set_ylabel("Avg(SP), FP (orange)", color="red", fontsize=12)
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", colors="red")

    fig.tight_layout()
    return fig


def save_tp_histograms_per_file(
    final_filtered_dfs: Dict[str, pd.DataFrame],
    mdl_levels: List[int],
    filenames: List[str],
    output_mdl_dir: str,
    *,
    filename_col: str = "filename",
    hist_col: str = "m/z",
    bins: Union[int, List[float], np.ndarray] = 100,
    shared_bins: bool = True,
    coerce_basename: bool = True,
    strip_filenames: bool = True,
    figsize: Tuple[float, float] = (7, 4),
    dpi: int = 150,
) -> Dict[int, Dict[str, str]]:
    """
    Create per-file histograms of true positives for each MDL level.

    NOTE:
      To be consistent & cheap with the new FP/TP logic, you can pass in the
      same downselected filename list used inside compute_fp_tp (see usage below).
    """
    # --- helper fns (unchanged) ---
    def _norm_name(s: str) -> str:
        s2 = str(s)
        if strip_filenames:
            s2 = s2.strip()
        if coerce_basename:
            s2 = os.path.basename(s2)
        return s2

    def _sanitize_for_path(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", s)

    def _ensure_hist_col(df: pd.DataFrame) -> str:
        if hist_col in df.columns:
            return hist_col
        if "I" in df.columns:
            return "I"
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
        return hist_col

    if not isinstance(output_mdl_dir, str) or not output_mdl_dir:
        raise ValueError("`output_mdl_dir` must be a valid path to your MDL folder.")
    os.makedirs(output_mdl_dir, exist_ok=True)
    base_hist_dir = os.path.join(output_mdl_dir, "histograms")
    os.makedirs(base_hist_dir, exist_ok=True)

    filenames_norm = [_norm_name(f) for f in (filenames or [])]
    out_map: Dict[int, Dict[str, str]] = {}

    for level in mdl_levels:
        key = f"mdl_{level}"
        df_lvl = final_filtered_dfs.get(key)
        level_dir = os.path.join(base_hist_dir, f"MDL_{level}")
        os.makedirs(level_dir, exist_ok=True)
        out_map[level] = {}

        if not isinstance(df_lvl, pd.DataFrame) or df_lvl.empty:
            # emit empty histograms for each requested file
            for fn in filenames_norm:
                out_path = os.path.join(level_dir, f"hist_{_sanitize_for_path(fn)}.png")
                fig, ax = plt.subplots(figsize=figsize)
                ax.set_title(f"MDL {level} — {fn} (0 TPs)")
                ax.set_xlabel(hist_col)
                ax.set_ylabel("Count of true peaks")
                ax.hist([], bins=bins)
                fig.tight_layout()
                fig.savefig(out_path, dpi=dpi)
                plt.close(fig)
                out_map[level][fn] = out_path
            continue

        if filename_col not in df_lvl.columns:
            chosen_col = _ensure_hist_col(df_lvl)
            data_all = pd.to_numeric(df_lvl[chosen_col], errors="coerce").dropna().to_numpy()
            edges = np.histogram_bin_edges(data_all, bins=bins) if shared_bins else bins
            for fn in (filenames_norm or ["combined"]):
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

        col = df_lvl[filename_col].astype(str)
        if strip_filenames:
            col = col.str.strip()
        if coerce_basename:
            col = col.apply(os.path.basename)
        df_lvl = df_lvl.assign(__fname_norm=col)

        chosen_col = _ensure_hist_col(df_lvl)
        vals_all = pd.to_numeric(df_lvl[chosen_col], errors="coerce").dropna().to_numpy()
        if shared_bins and vals_all.size > 0:
            edges = np.histogram_bin_edges(vals_all, bins=bins)
        else:
            edges = bins

        files_to_plot = filenames_norm or sorted(
            df_lvl["__fname_norm"].dropna().unique().tolist()
        )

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

