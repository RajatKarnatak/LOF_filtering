import numpy as np
import pandas as pd

# Function to normalize data with quantiles
def data_normalize(dfx):
    q50 = np.quantile(dfx['I'], 0.5)
    q25 = np.quantile(dfx['I'], 0.25)
    q75 = np.quantile(dfx['I'], 0.75)
    zdfx = (dfx['I'] - q50) / np.abs(q75 - q25)
    qnts = [q25, q50, q75] 
    return zdfx, qnts

def sample_uniformly(df, x_col, y_col=None, bins=30, sample_size_per_bin=5,
                          plot_histogram=False, random_seed=None):
    """
    Sample data uniformly from both highly concentrated and sparsely 
    concentrated axis regions.
    
    Parameters:
    - df: pd.DataFrame, the input DataFrame.
    - x_col: str, the column name for the x-axis values.
    - y_col: (unused here, but kept for signature compatibility)
    - bins: int, number of bins for the histogram (default is 30).
    - sample_size_per_bin: int, samples to take from each bin (default is 5).
    - plot_histogram: bool, if True you could plot a histogram (unused here).
    - random_seed: int, random seed for reproducibility (default is None).
    
    Returns:
    - pd.DataFrame, the sampled DataFrame
    - list of int, the sampled row indices.
    """
    np.random.seed(random_seed)

    # 1) Compute bin edges
    bin_edges = np.histogram_bin_edges(df[x_col], bins=bins)

    # 2) Digitize x-values to get bin indices
    bin_indices = np.digitize(df[x_col], bin_edges, right=True) - 1
    # Make sure any points on the extreme right edge fall into the last bin
    bin_indices[bin_indices == bins] = bins - 1

    # 3) Group row indices by bin in a single pass
    binned_index_dict = {}
    for i, bin_id in enumerate(bin_indices):
        binned_index_dict.setdefault(bin_id, []).append(i)
    
    # 4) For each bin, randomly choose up to sample_size_per_bin indices
    sampled_indices = []
    for bin_id, indices_list in binned_index_dict.items():
        if len(indices_list) > 0:
            # sample_count is whichever is smaller:
            sample_count = min(len(indices_list), sample_size_per_bin)
            chosen = np.random.choice(indices_list, size=sample_count, replace=False)
            sampled_indices.extend(chosen)
    
    # 5) Return the sampled dataframe and the list of indices
    sampled_df = df.iloc[sampled_indices]
    return sampled_df, sampled_indices

