import numpy as np
import pandas as pd
from Routines.data_normalization import data_normalize
from scipy import stats
from pygam import LinearGAM, s

BLANK_FILENAMES = [
    "./data/blanks/masslists_blank_instrumental_1-1-1_1_50637.csv",
    "./data/blanks/masslists_blank_instrumental_1-1-1_1_50816.csv",
]

def load_blank_data():
    """Load and concatenate blank data from multiple files."""
    blank_dataframes = []
    for filename in BLANK_FILENAMES:
        df_blank = pd.read_csv(filename, low_memory=False)
        blank_dataframes.append(df_blank)
    return pd.concat(blank_dataframes, ignore_index=True)

def fit_gam_models(lam=10000):
    # Load blank data
    blank_data = load_blank_data()
    # Fit the GAM models using the blank data
    gam_blank = LinearGAM(s(0), lam=lam)
    gam_blank.fit(blank_data['m/z'], data_normalize(blank_data))

    gam_blank_n = LinearGAM(s(0), lam=lam)
    gam_blank_n.fit(blank_data['m/z'], blank_data[' I'])

#    # Save the models to a file
#    with open('gam_models.pkl', 'wb') as f:
#        pickle.dump((gam_blank, gam_blank_n), f)
    print("GAM models have been fitted and saved.")
    return blank_data, gam_blank, gam_blank_n

# Example usage:
#blank_data = load_blank_data()  # Load your blank data
#fit_gam_models(blank_data)

def calculate_mdl_limits(df, MDL_LEVELS, blank_data, gam_blank, gam_blank_n, progress_callback=None):
    """
    Parameters:
    - df (pd.DataFrame): Input DataFrame containing analyte data.
    - MDL_LEVELS (list): List of MDL levels to calculate.
    - gam_blank (LinearGAM): Pre-fitted GAM model for blank data normalization.
    - gam_blank_n (LinearGAM): Pre-fitted GAM model for blank data intensity.
    - progress_callback (function): Function to update progress.

    Returns:
    - mdl_limits_n (list): List of MDL limits for intensity normalization.
    - mdl_limits (list): List of MDL limits for z-score normalization.
    """
    if progress_callback:
        progress_callback(0.1)
    # Calculate z-scores for blanks
    blank_zscores = data_normalize(blank_data)  # Adjust column name as per your data
    print('worked fine')
    # Predict using pre-fitted GAM models
    gams = gam_blank.predict(df['m/z'])
    print(gams)
    gams_n = gam_blank_n.predict(df['m/z'])
    print(gams_n)
    if progress_callback:
        progress_callback(0.8)

    # Calculate MDL limits for each level
    mdl_limits = []
    mdl_limits_n = []
    for level in MDL_LEVELS:
        mdl_limit = gams + level * np.std(blank_zscores)
        mdl_limit_n = gams_n + level *np.std(blank_data[' I'])
        mdl_limits.append(mdl_limit)
        mdl_limits_n.append(mdl_limit_n)
        
    if progress_callback:
        progress_callback(1.0)

    return blank_zscores, mdl_limits_n, mdl_limits