import numpy as np
import pandas as pd
from collections import defaultdict
import os
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

def remove_outliers_quantile_regression(data, mz_col="m/z", y_col="Res.",
                                        quantile=0.5):
    """
    Removes outliers based on quantile regression and density-based residual thresholding.

    Parameters:
        data (pd.DataFrame): Input dataframe with at least `mz_col` and `intensity_col`.
        mz_col (str): Column name for m/z values.
        intensity_col (str): Column name for intensity values.
        quantile (float): Quantile for the regression model (default is 0.5 for median).

    Returns:
        pd.DataFrame: Filtered dataframe with outliers removed.
    """
    # Log-transform m/z and intensity
    data['log_mz'] = np.log(data[mz_col])
    data['log_y_col'] = np.log(np.float32(data[y_col]))

    # Fit quantile regression model
    model = QuantReg(data['log_y_col'], sm.add_constant(data['log_mz']))
    result = model.fit(q=quantile)

    # Compute residuals
    data['residuals'] = result.resid

    # Density estimation of residuals
    data_residuals = data['residuals']
    # kde = gaussian_kde(data_residuals)
    # residual_range = np.linspace(data_residuals.min(), data_residuals.max(), 1000)
    # density = kde(residual_range)

    ### METHOD 1 works
    # Quantile‑of‑absolute‑residuals (σ‑clipping without the σ)
    # Instead of looking for a break in the density, take a high
    # empirical quantile of the absolute residuals.
    # Everything past that point is a side‑band candidate.
    # Why it works:
    # You never assume the residuals are Gaussian and you don’t
    # need a smooth density estimate—only the rank order of magnitudes.
    # Fine‑tune: change 0.98 to 0.97 or 0.99 as needed.

    cut = data_residuals.quantile(0.98)   # keep 99 % closest to the fit
    clean = data.loc[data_residuals <= cut]

    ### METHOD 2 Works
    # Piece‑wise linear envelopes (Peirce / Chauvenet)
    # Fit the median regression as before, but then model the
    # upper and lower 95 % quantile regressions as envelopes.
    # Points outside both envelopes are removed.
    # Why it works:
    # Everything is self‑consistent—we never leave the quantile‑regression
    # framework—and no smoothing parameters are involved.

#    upper = QuantReg(data['log_intensity'], sm.add_constant(data['log_mz'])).fit(q=0.98)
#    lower = QuantReg(data['log_intensity'], sm.add_constant(data['log_mz'])).fit(q=0.02)

#    pred_u = upper.predict(sm.add_constant(data['log_mz']))
#    pred_l = lower.predict(sm.add_constant(data['log_mz']))

#    mask   = (data['log_intensity'] <= pred_u) & (data['log_intensity'] >= pred_l)
#    clean  = data.loc[mask]

    # Drop intermediate columns to return cleaned data
    return clean # filtered_data #.drop(columns=['log_mz', 'log_intensity', 'residuals'])


# ------------------------------------------------------------------------------
# 4) Filter each DataFrame based on each MDL level
# ------------------------------------------------------------------------------
def filter_mdl_results(
    mdl_extended_dfs: list[pd.DataFrame],
) -> dict[str, list[pd.DataFrame]]:
    """
    Given a list of DataFrames each containing 'mdl_*' columns,
    filter where I > mdl_* for each column.
    Returns a dict keyed by mdl_*, each containing a list of filtered DataFrames.
    """

    mdl_filtered_data = defaultdict(list)

    # Identify all mdl_* columns across all DataFrames
    all_mdl_cols = set()
    for df in mdl_extended_dfs:
        all_mdl_cols.update([col for col in df.columns if col.startswith("mdl_")])
    all_mdl_cols = sorted(all_mdl_cols)

    # Filter each DataFrame in results for each mdl_* column
    for df in mdl_extended_dfs:
        for mdl_col in all_mdl_cols:
            if mdl_col in df.columns:
                mask = df["I"] > df[mdl_col]
                filtered_df = pd.DataFrame(
                    {
                        "m/z": df.loc[mask, "m/z"],
                        mdl_col: df.loc[mask, mdl_col],
                        "I": df.loc[mask, "I"],
                        "Res.": df.loc[mask, "Res."],
                        "filename": df["filename"].iloc[0],
                    }
                )
                mdl_filtered_data[mdl_col].append(filtered_df)

    return mdl_filtered_data


# ------------------------------------------------------------------------------
# 5) Concatenate + remove outliers for each MDL level
# ------------------------------------------------------------------------------
def concatenate_and_remove_outliers(
    mdl_filtered_data: dict[str, list[pd.DataFrame]],
    mz_col: str = "m/z",
    y_col: str = "Res.",
    remove_outliers: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    For each MDL level, concatenates the partial DataFrames, optionally applies
    the quantile-regression-based outlier removal.
    """
    final_filtered_dfs = {}

    for mdl_col, df_list in mdl_filtered_data.items():
        if df_list:
            concatenated = pd.concat(df_list, ignore_index=True)
        else:
            concatenated = pd.DataFrame()

        if remove_outliers:
            # remove_outliers_quantile_regression is your custom routine
            filtered = remove_outliers_quantile_regression(
                concatenated, mz_col=mz_col, y_col=y_col,
            )
        else:
            filtered = concatenated

        final_filtered_dfs[mdl_col] = filtered

    return final_filtered_dfs


# ------------------------------------------------------------------------------
# 6) Save final DataFrames to CSV
# ------------------------------------------------------------------------------
def save_filtered_dfs_to_csv(
    final_filtered_dfs: dict[str, pd.DataFrame], output_dir: str
) -> None:
    """
    Saves each DataFrame in `final_filtered_dfs` to CSV,
    naming files as 'filtered_{mdl_col}.csv'
    """
    os.makedirs(output_dir, exist_ok=True)
    for mdl_col, df in final_filtered_dfs.items():
        outfile_name = f"filtered_{mdl_col}.csv"
        output_path = os.path.join(output_dir, outfile_name)
        df.to_csv(output_path, index=False)
        print(f"Saved {output_path}")
