import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy import stats
import numpy as np
from Routines.MDL.calculate_mdl import calculate_mdl_limits, load_blank_data
from Routines.data_normalization import data_normalize, sample_uniformly
import multiprocessing as mp

def compute_fp_tp(sample_zscores, mdl_limits_sample, blank_zscores, mdl_limits_blanks, mdl_levels, rindex):
    reduced_sample_zscore = sample_zscores.loc[rindex]
    reduced_sample_mdl = np.array(mdl_limits_sample)[:, rindex]
    reduced_blank_zscore = blank_zscores.iloc[rindex]
    reduced_blank_mdl = np.array(mdl_limits_blanks)[:, rindex]
    fps = []
    tps = []
    Tps = []
    for i, _ in enumerate(mdl_levels):
        fps.append(np.sum(reduced_blank_zscore > reduced_blank_mdl[i]))
        tps.append(np.sum(reduced_sample_zscore > reduced_sample_mdl[i]))
        Tps.append(np.sum(sample_zscores > mdl_limits_sample[i]))
    return fps, tps, Tps

def process_single_ensemble(df_sample, sample_zscores, mdl_limits_sample, blank_zscores, mdl_limits_blanks, mdl_levels):
    df_sample_reduced, rindex = sample_uniformly(df_sample, 'm/z', ' I', bins=1024, sample_size_per_bin=1, plot_histogram=False)
    rindex = np.array(rindex, dtype=np.int32)
    return compute_fp_tp(sample_zscores, mdl_limits_sample, blank_zscores, mdl_limits_blanks, mdl_levels, rindex)

def FPandTPplot(df_sample, mdl_levels, num_cores=None):
    sample_zscores = data_normalize(df_sample)
    mdl_range = np.arange(0, 10, 0.25)
    df_blank = load_blank_data()
    blank_zscores, mdl_limits_blanks = calculate_mdl_limits(df_blank, mdl_range)
    _, mdl_limits_sample = calculate_mdl_limits(df_sample, mdl_range)
    
    xfps = []  # storing values for statistics
    xtps = []  # storing values for statistics
    Tps_combined = []
    Nensemble = 32  
    
    tasks = [(df_sample, sample_zscores, mdl_limits_sample, blank_zscores, mdl_limits_blanks, mdl_range) for _ in range(Nensemble)]

    # Create a multiprocessing pool with the specified number of cores
    with mp.Pool(num_cores) as pool:
        results = pool.starmap(process_single_ensemble, tasks)
    
    for fps, tps, Tps in results:
        xfps.append(fps)
        xtps.append(tps)
        Tps_combined.append(Tps)
    
    xfps = np.array(xfps)
    xtps = np.array(xtps)
    xTps_combined = np.array(Tps_combined)
    
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(1, 1, 1)
    # Calculate the median of ratios for each MDL level
    median_ratios = np.median(xfps / xtps, axis=0)
    for j, _ in enumerate(mdl_range):
        if j == np.shape(mdl_range)[0] - 1:
            ax1.plot(mdl_range, median_ratios, 'ko', label='median(#False positives/#Total Peaks)')
        else:
            ax1.plot(mdl_range, median_ratios, 'ko')
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.plot(mdl_range, np.mean(xTps_combined, axis=0), 'ro', label='Total peaks in sample')
    ax2.tick_params(axis='y', labelcolor=color2)
    # Use ScalarFormatter and set_useOffset
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax2.yaxis.set_major_formatter(formatter)
    ax1.set_xlabel('MDL levels', fontsize=20)
    ax1.tick_params(axis='both', which='major', labelsize=15)  # Increase tick sizes
    ax2.tick_params(axis='both', which='major', labelsize=15)  # Increase tick sizes    
    ax1.legend(fontsize=15, loc='upper left', bbox_to_anchor=(0.35, 1))  # Move the first legend outside the plot
    ax2.legend(fontsize=15, loc='upper right', bbox_to_anchor=(1.0, 0.8))  # Move the second legend outside the plot
    
    # Add vertical dotted lines at mdl_levels with different alphas and thicknesses
    max_mdl = np.max(mdl_levels)
    for mdl in mdl_levels:
        alpha = mdl / max_mdl
        linewidth = 1 + (mdl / max_mdl) * 2  # Base thickness of 1, scales up to 3
        ax1.axvline(x=mdl, color='black', linestyle='--', alpha=alpha, linewidth=linewidth, label=f'MDL {mdl}')
    
    ax1.legend(fontsize=15, loc='upper left', bbox_to_anchor=(0.35, 1))  # Adjust legend after adding vertical lines

    return fig

