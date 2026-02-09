import numpy as np
import pandas as pd  # type: ignore
from concurrent.futures import ProcessPoolExecutor

# Import custom routines
from Routines.MDL.calculate_mdl import calculate_gams_blank, calculate_mdl_limits
from Routines.data_normalization import data_normalize, sample_uniformly

# ------------------------------------------------------------------------------
# 2) Wrapper that calls custom MDL calculation
# ------------------------------------------------------------------------------
def mdl_calculation_wrapper(
    df: pd.DataFrame,
    df_blanks: pd.DataFrame,
    mdl_levels: list[int],
    gams_blank: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]] | tuple[None, None]:
    """
    Perform the MDL calculation using `calculate_mdl_limits`.
    Returns:
        (mdl_limits_n, mdl_limits)
        or (None, None) if an error occurs.
    """
    try:
        result = calculate_mdl_limits(df, df_blanks, mdl_levels, gams_blank)
        if result is None or len(result) != 3:
            print("Warning: calculate_mdl_limits returned an unexpected result.")
            return None, None
        _, mdl_limits_n, mdl_limits = result
        return mdl_limits_n, mdl_limits
    except Exception as e:
        print(f"Error during MDL calculation: {e}")
        return None, None


# ------------------------------------------------------------------------------
# 3) Parallel MDL Calculation for a list of DataFrames
# ------------------------------------------------------------------------------
def parallel_mdl_calculation(
    dataframes: list[pd.DataFrame],
    filenames: list[str],
    df_blanks: pd.DataFrame,
    mdl_levels: list[int],
) -> tuple[list[pd.DataFrame], list[list[np.ndarray]]]:
    """
    Executes the MDL calculations in parallel across multiple DataFrames.
    Returns:
        results (list of DataFrames with new mdl_* columns appended),
        mdl_limits_list (list of 'mdl_limits' for each DF).
    """

    gams_blank = calculate_gams_blank(df_blanks)
    max_workers = len(dataframes)

    # Will hold extended DataFrames (with mdl_* columns)
    results = []
    # Will store 'mdl_limits' for each file (if needed)
    mdl_limits_list = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(
                mdl_calculation_wrapper, df, df_blanks, mdl_levels, gams_blank
            ): filename
            for df, filename in zip(dataframes, filenames)
        }

        for future in future_to_file:
            filename = future_to_file[future]
            try:
                mdl_limits_n, mdl_limits = future.result()
                if mdl_limits_n is None or mdl_limits is None:
                    print(f"Error processing file {filename}: No valid result returned.")
                    continue

                mdl_limits_list.append(mdl_limits)

                # Retrieve the original DataFrame
                df_original = dataframes[filenames.index(filename)]

                # Construct extended DataFrame with dynamic mdl_* columns
                columns_dict = {
                    "m/z": df_original["m/z"],
                    "I": df_original["I"],
                    "S/N": df_original["S/N"],
                    "Res.": df_original["Res."],
                    "filename": filename,
                }
                for i, val in enumerate(mdl_limits_n, start=1):
                    columns_dict[f"mdl_{i}"] = val

                mdl_limits_df = pd.DataFrame(columns_dict)
                results.append(mdl_limits_df)

            except Exception as e:
                print(f"Error processing file {filename}: {e}")

    return results, mdl_limits_list

