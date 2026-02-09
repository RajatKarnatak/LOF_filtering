import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# 0) Utility: Convert DataFrame to CSV (e.g., for Streamlit downloads)
# ------------------------------------------------------------------------------
def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to CSV (UTF-8) and return as bytes."""
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------------------
# 1) Read data
# ------------------------------------------------------------------------------
def read_csv_files(file_paths: list) -> tuple[list[pd.DataFrame], list[str]]:
    """
    Given a list of file paths, read them into DataFrames.
    Returns:
        dataframes (list): a list of DataFrames
        filenames (list): a list of file paths (or processed names)
    """
    dataframes = []
    filenames = []
    for path in file_paths:
        try:
            df = pd.read_csv(path, low_memory=False)
            df.columns = df.columns.str.strip()
            dataframes.append(df)
            filenames.append(path)
        except Exception as e:
            print(f"Error reading {path}: {e}")
    return dataframes, filenames

