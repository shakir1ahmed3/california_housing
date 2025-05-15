# src/housing_predictor/data_ingestion.py
from pathlib import Path
import pandas as pd
import tarfile
import urllib.request
from sklearn.model_selection import train_test_split
import numpy as np

import requests
from pathlib import Path
import tarfile
import pandas as pd
from zlib import crc32
def load_housing_data(config):
    url = config["data"]["url"]
    tarball_path = Path(config["data"]["raw_path"])
    
    # Download the file if it doesn't exist
    if not tarball_path.is_file():
        response = requests.get(url)
        if response.status_code == 200:
            tarball_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tarball_path, 'wb') as f:
                f.write(response.content)
        else:
            raise Exception(f"Failed to download data: {response.status_code}")
    
    # Extract the tarball
    with tarfile.open(tarball_path, "r:gz") as tar:
        tar.extractall(path=tarball_path.parent)
    # Automatically search for the CSV file within the extraction directory
    csv_files = list(tarball_path.parent.rglob("housing.csv"))
    if not csv_files:
        raise FileNotFoundError("housing.csv not found in the extracted directory.")
    csv_path = csv_files[0]  # Use the first match if there are multiple
    
    return pd.read_csv(csv_path)

def split_data(df, config):
    """Split data into training and test sets with stratification."""
    df["income_cat"] = pd.cut(
        df["median_income"],
        bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
        labels=[1, 2, 3, 4, 5]
    )
    train_set, test_set = train_test_split(
        df,
        test_size=config["test_size"],
        stratify=df["income_cat"],
        random_state=config["random_state"]
    )
    # Drop income_cat after splitting
    train_set = train_set.drop("income_cat", axis=1)
    test_set = test_set.drop("income_cat", axis=1)
    return train_set, test_set
def _is_id_in_test_set(identifier, test_ratio):
    """Checks if an identifier should be in the test set based on its hash."""
    # Ensure identifier is an integer for crc32 compatibility if it's not already
    # For example, if using string IDs, you might hash the string to an int first
    # For this project, the IDs (index or generated from lat/lon) are numeric.
    return crc32(np.int64(identifier)) < test_ratio * (2**32)

def stratified_hash_split(df, id_column_name, strata_column_name, config):
    """
    Splits data into training and test sets using stratified sampling
    based on 'strata_column_name' and deterministic assignment using a hash
    of 'id_column_name'.

    Args:
        df (pd.DataFrame): The input DataFrame.
        id_column_name (str): The name of the column containing unique identifiers.
                              If 'index', the DataFrame's index will be used.
                              elif 'generated_id', latitude and longitude will be used.
        strata_column_name (str): The name of the column to stratify by.
                                  'income_cat' is recommended
        config (dict): Configuration dictionary, e.g., for random_state if needed.

    Returns:
        tuple: (train_set, test_set) DataFrames.
    """
    data_with_id = df.copy()
    if strata_column_name:
            if strata_column_name == "income_cat" and "income_cat" not in data_with_id.columns:
                data_with_id["income_cat"] = pd.cut(
                    data_with_id["median_income"],
                    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                    labels=[1, 2, 3, 4, 5]
                )
            if strata_column_name not in data_with_id.columns:
                raise ValueError(f"Strata column '{strata_column_name}' not found. Available: {data_with_id.columns.tolist()}")
    # CASE 1: No ID (thus no hash-based splitting)
    if not id_column_name:
        if config is None or "random_state" not in config:
            raise ValueError("When no id_column_name is provided, config must have 'random_state'.")
        if strata_column_name:
            # Use train_test_split with stratification.
            train_set, test_set = train_test_split(
                data_with_id,
                test_size=config["test_size"],
                stratify=data_with_id[strata_column_name],
                random_state=config["random_state"]
            )
        else:
            # Use train_test_split without stratification.
            train_set, test_set = train_test_split(
                data_with_id,
                test_size=config["test_size"],
                random_state=config["random_state"]
            )
        if strata_column_name == "income_cat":
            if "income_cat" in train_set.columns:
                train_set.drop("income_cat", axis=1, inplace=True)
            if "income_cat" in test_set.columns:
                test_set.drop("income_cat", axis=1, inplace=True)    
        return train_set.copy(), test_set.copy()
 
    # Prepare the ID column
    if id_column_name == 'index':
        # If using the DataFrame's current index and it's not already a column
        if data_with_id.index.name != 'index_col_for_split': # Avoid re-adding if already named
            data_with_id = data_with_id.reset_index().rename(columns={'index': 'index_col_for_split'})
        effective_id_column = 'index_col_for_split'
    elif id_column_name == 'generated_id': 
        data_with_id['generated_id'] = data_with_id["longitude"] * 1000 + data_with_id["latitude"]
        effective_id_column = 'generated_id'
    else:
        effective_id_column = id_column_name

    
    if effective_id_column not in data_with_id.columns:
        raise ValueError(f"ID column '{effective_id_column}' not found. Available: {data_with_id.columns.tolist()}")


    train_indices = []
    test_indices = []

    for stratum_value in data_with_id[strata_column_name].unique():
        stratum_data = data_with_id[data_with_id[strata_column_name] == stratum_value]
        
        # Determine which instances in this stratum go to the test set based on their ID hash
        # The lambda function applies _is_id_in_test_set to each ID in the stratum
        in_test_stratum_mask = stratum_data[effective_id_column].apply(
            lambda id_val: _is_id_in_test_set(id_val, config["test_size"])
        )
        
        # Use the mask to get the original indices of these instances
        current_test_indices = stratum_data[in_test_stratum_mask].index
        current_train_indices = stratum_data[~in_test_stratum_mask].index
        
        test_indices.extend(current_test_indices)
        train_indices.extend(current_train_indices)
        
    # Create final train and test sets using .loc with the original DataFrame's indices
    train_set = df.loc[train_indices].copy() # Use .copy() to avoid SettingWithCopyWarning later
    test_set = df.loc[test_indices].copy()

    # drop the strata column if it was temporarily created and is no longer needed
    if strata_column_name == "income_cat":
        if "income_cat" in train_set.columns:
             train_set.drop("income_cat", axis=1, inplace=True)
        if "income_cat" in test_set.columns:
             test_set.drop("income_cat", axis=1, inplace=True)
             
    return train_set, test_set
if __name__ == "__main__":
    from config import load_config
    config = load_config()
    housing = load_housing_data(config)
    train_set, test_set = split_data(housing, config)
    print(f"Training set size: {len(train_set)}, Test set size: {len(test_set)}")