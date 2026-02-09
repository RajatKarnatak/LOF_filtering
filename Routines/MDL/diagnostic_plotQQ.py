import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
from scipy import stats
from Routines.MDL.calculate_mdl import calculate_mdl_limits
from Routines.data_normalization import data_normalize, sample_uniformly

def QQ_plot_calculation(df_sample, df_blanks):
    analyte_zscores, _ = data_normalize(df_sample)
    blank_zscores, _ = data_normalize(df_blanks)
    (osm_blank, osr_blank), (slope_blank, intercept_blank, r_blank) = stats.probplot(blank_zscores, dist="norm")
    (osm_sample, osr_sample), (slope_sample, intercept_sample, r_sample) = stats.probplot(analyte_zscores, dist="norm")

    return osm_blank, osr_blank, osm_sample, osr_sample     

def QQ_plot(osm_blank, osr_blank, osm_sample, osr_sample, mdl_levels):
    # Q-Q Plot
    # Plot blank data
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(osm_blank, osr_blank, '.', color='blue', label='blank')  # Blue circles for blank
    ax.plot(osm_sample, osr_sample, '.', color='orange', label='sample')  # Orange crosses for analyte
    ax.set_yscale('log')
    # Add vertical dotted lines at mdl_levels with different alphas and thicknesses
    max_mdl = np.max(mdl_levels)
    for mdl in mdl_levels:
        alpha = mdl / max_mdl
        linewidth = 1 + (mdl / max_mdl) * 2  # Base thickness of 1, scales up to 3
        ax.axvline(x=mdl, color='black', linestyle='--', alpha=alpha, linewidth=linewidth, label=f'MDL {mdl}')    
    ax.set_xlabel('Theoretical Quantiles (blanks)', fontsize=20)
    ax.set_ylabel('Sample Quantiles', fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=15)  # Increase tick sizes
    ax.set_xlim([0, 5])
    ax.legend(fontsize=15)  # Increase the font size of the legend
    plt.tight_layout()
    return fig
