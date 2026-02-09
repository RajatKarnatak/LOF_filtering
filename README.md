# LOF_filtering
Uses LOF to denoise sample data based on blanks (noise file). Noise type points are inliers, normal peaks are outliers.
  The script is a high-throughput, memory-optimized Python pipeline for detecting
  outliers in mass-spectrometry CSV data with LocalOutlierFactor (LOF). It reads all sample files
  once, then processes each blank (noise) file independently: fits a GAM baseline on the blank, computes
  residual-based 3D features, sweeps candidate k values, and selects the best k using a bootstrap
  objective mean(TP_rate - FP_rate). The script is optimized for large datasets via float32 arrays,
  chunked GAM/LOF prediction, hashed training caps, pre-binned stratified bootstrap sampling, and
  bounded parallelism. For each blank, it writes diagnostic plots (global and per-file) plus a
  run_summary.json under OUT_DIR_ROOT/<blank_name>/.

