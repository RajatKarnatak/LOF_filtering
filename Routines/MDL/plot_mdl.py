import matplotlib.pyplot as plt
from scipy import stats
from scipy import stats
from Routines.data_normalization import data_normalize, sample_uniformly

def sample_plotting_mdl(df):
    dfr, rindex = sample_uniformly(df, 'm/z', 'I',
                                   bins=8000,
                                   sample_size_per_bin = 1,
                                   plot_histogram=False) ## PICKING DATA SUBSET UNIFORMLY
    return dfr, rindex

def plotting_mdl(df, dfr, rindex, mdl_limits): ##  FUNCTION TO PLOT MDL LIMITS ALONG WITH Z-SCORED SAMPLE DATA
    analyte_zscores, _ = data_normalize(df)
    dfr_zscore = analyte_zscores.loc[rindex]

    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(dfr['m/z'], dfr_zscore, '.', label = "data")
    ax.plot(df['m/z'], mdl_limits[0],'-', linewidth = 5, label = "MDL-1")
    ax.plot(df['m/z'], mdl_limits[1],'-', linewidth = 5, label = "MDL-2")
    ax.plot(df['m/z'], mdl_limits[2],'-', linewidth = 5, label = "MDL-3")
    ax.set_ylim([-2, 10])
    ax.set_xlabel('m/z', fontsize = 20)
    ax.set_ylabel('normalized intensity', fontsize = 20)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.legend()
    plt.tight_layout()
    return fig

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Mapping

def plot_mdl_comparison(
    mdl_filtered_data: Mapping[str, list[pd.DataFrame]],
    final_filtered_dfs: Mapping[str, pd.DataFrame],
    mdl_levels: tuple[str, ...] = ("mdl_1", "mdl_2", "mdl_3"),
    y_max: int = 5_000_000,
    marker_size: int = 5,
    marker_alpha: float = 0.6,
):
    """
    Return a matplotlib Figure with three stacked sub‑plots
    (before vs. after filtering for each MDL level).
    """

    fig, axes = plt.subplots(
        nrows=len(mdl_levels), ncols=1,
        figsize=(4, 6),
        sharex=True, sharey=True
    )

    mkw = dict(ms=marker_size, alpha=marker_alpha)

    for ax, mdl in zip(axes, mdl_levels):
        # ---- before filter -------------------------------------------------
        bef_df = pd.concat(mdl_filtered_data[mdl], ignore_index=True)

        # force numeric dtype and drop rows that failed the conversion
        bef_df["m/z"]  = pd.to_numeric(bef_df["m/z"],  errors="coerce")
        bef_df["Res."] = pd.to_numeric(bef_df["Res."], errors="coerce")
        bef_df = bef_df.dropna(subset=["m/z", "Res."])

        ax.plot(bef_df["m/z"].to_numpy(),
                bef_df["Res."].to_numpy(),
                ".", label="before filter", **mkw)

        # ---- after filter --------------------------------------------------
        aft_df = final_filtered_dfs[mdl].copy()
        aft_df["m/z"]  = pd.to_numeric(aft_df["m/z"],  errors="coerce")
        aft_df["Res."] = pd.to_numeric(aft_df["Res."], errors="coerce")
        aft_df = aft_df.dropna(subset=["m/z", "Res."])

        ax.plot(aft_df["m/z"].to_numpy(),
                aft_df["Res."].to_numpy(),
                ".", label="after filter", **mkw)

        # cosmetics
        ax.set_title(mdl)
        ax.set_ylabel("Resolution")
        ax.legend(frameon=False, loc="upper right")
        if y_max:
            ax.set_ylim(0, y_max)

    axes[-1].set_xlabel("m/z")
    axes[0].set_ylabel("Resolution")
    axes[0].legend(frameon=False, loc="upper right")
    plt.tight_layout()

    return fig
