import numpy as np
import pandas as pd
from Routines.data_normalization import data_normalize
from scipy import stats
from pygam import LinearGAM, s

def calculate_gams_blank(blank_data):
    blank_zscores, _ = data_normalize(blank_data) # Adjust column name as per your data
    lam = 10000                                   # to avoid overfitting, pick accordingly
    gam_blank = LinearGAM(s(0), lam=lam)          # Customize splines here if needed
    gam_blank.fit(blank_data['m/z'], blank_zscores)  # fitting gam to blank data
    return gam_blank

def calculate_mdl_limits(df: pd.DataFrame,
                         df_blanks: pd.DataFrame,
                         MDL_LEVELS: list,
                         gam_blank):
    """
    Compute MDL limits using the std of *blank residuals* after removing the GAM baseline.

    Parameters
    ----------
    df : pd.DataFrame
        Target dataframe for which MDL thresholds are produced (length of outputs).
    df_blanks : pd.DataFrame
        Blank dataframe used to estimate residual variance and robust intensity scale.
    MDL_LEVELS : list[float]
        MDL multipliers (k).
    gam_blank : fitted GAM
        GAM fitted on blanks vs m/z (e.g., from calculate_gams_blank).

    Returns
    -------
    blank_zscores : np.ndarray
        Z-scores computed on the *blanks* (len == len(df_blanks)).
    mdl_limits_n : list[np.ndarray]
        MDL thresholds for `df` on the intensity-like “n” scale
        (each array len == len(df)).
    mdl_limits : list[np.ndarray]
        MDL thresholds for `df` on the z-score scale
        (each array len == len(df)).
    """

    # ---- Column checks ----
    if 'm/z' not in df.columns or 'm/z' not in df_blanks.columns:
        raise KeyError("Expected 'm/z' in both df and df_blanks.")
    if 'I' not in df_blanks.columns:
        raise KeyError("Expected 'I' column in df_blanks for robust scaling.")

    # ---- Z-scores on blanks (for residual sigma) ----
    tmp_norm, qlist = data_normalize(df_blanks) # extract zscored data and quantiles
    blank_zscores = np.asarray(tmp_norm, dtype=float).ravel()
    mz_blank = np.asarray(df_blanks['m/z'], dtype=float).ravel()
    base_blank = np.asarray(gam_blank.predict(mz_blank), dtype=float).ravel()

    # Std on z-scale from *blank residuals*
    resid_blank = blank_zscores - base_blank
    # use nanstd to be robust to any NaNs that might slip in
    sigma_z = float(np.nanstd(resid_blank, ddof=0))

    # ---- Threshold baseline on the target df ----
    mz_df = np.asarray(df['m/z'], dtype=float).ravel()
    base_df = np.asarray(gam_blank.predict(mz_df), dtype=float).ravel()

    # MDL thresholds on z-scale for df
    mdl_limits = [base_df + (level * sigma_z) for level in MDL_LEVELS]

    # ---- “n” scale (back-transformed) using robust blank scale ----
    q50  = float(qlist[1]) #float(np.nanquantile(df_blanks['I'], 0.50))
    q25  = float(qlist[0]) #float(np.nanquantile(df_blanks['I'], 0.25))
    q75  = float(qlist[2]) #float(np.nanquantile(df_blanks['I'], 0.75))
    scale_I = abs(q75 - q25)  # robust scale factor

    base_df_n = base_df * scale_I + q50
    sigma_n   = sigma_z * scale_I
    mdl_limits_n = [base_df_n + (level * sigma_n) for level in MDL_LEVELS]

    return blank_zscores, mdl_limits_n, mdl_limits

