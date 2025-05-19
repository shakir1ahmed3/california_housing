from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import loguniform,randint,uniform
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
from src.housing_predictor.data_processing import get_preprocessing_pipeline
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array
from sklearn import set_config, config_context


class FeatureDropper(BaseEstimator, TransformerMixin):
    """
    Drop specified columns from a DataFrame or array.

    Returns NumPy array by default unless `set_output(transform="pandas")` is used.
    """
    def __init__(self, drop_names):
        self.drop_names = drop_names

    def fit(self, X, y=None):
        # Accept both DataFrame and ndarray
        self._is_dataframe = isinstance(X, pd.DataFrame)

        if self._is_dataframe:
            self.feature_names_in_ = X.columns.to_numpy()
        else:
            X = check_array(X, ensure_2d=True, dtype=None, ensure_all_finite="allow-nan")
            if not hasattr(self, "feature_names_in_"):
                raise RuntimeError(
                    "ColumnDropper requires feature_names_in_ to be set for array input."
                )

        self._orig_names = list(self.feature_names_in_)
        self._keep_idx = [i for i, name in enumerate(self._orig_names) if name not in self.drop_names]
        self._keep_names = [self._orig_names[i] for i in self._keep_idx]
        return self

    def transform(self, X):
        if self._is_dataframe:
            X_out = X[self._keep_names]
        else:
            X = check_array(X, ensure_2d=True, dtype=None, ensure_all_finite="allow-nan")
            X_out = X[:, self._keep_idx]

        # Output configuration
        if hasattr(self, '_output_config') and self._output_config.get("transform") == "pandas":
            return pd.DataFrame(X_out, columns=self._keep_names)

        return X_out

    def get_feature_names_out(self, input_features=None):
        return np.array(self._keep_names, dtype=object)

    def set_output(self, *, transform=None):
        self._output_config = {"transform": transform}
        return self

def tune_full_pipeline(df, search_type="grid"):
    """
    Build a full pipeline that includes preprocessing and a Random Forest regressor,
    then perform hyperparameter tuning using GridSearchCV.

    Args:
        housing (DataFrame): The raw housing data (including all features).
        housing_labels (Series or array-like): The target values.

    Returns:
        best_model: The best estimator from grid search.
        best_rmse (float): The best RMSE score (converted to a positive value).
    """
    # Get the preprocessing pipeline (defined in your data_processing.py
    preprocessing = get_preprocessing_pipeline()
    columns_to_drop = [
    "cat__ocean_proximity_NEAR OCEAN",
    "cat__ocean_proximity_NEAR BAY",
    "cat__ocean_proximity_ISLAND"
    ]

    # Build the full pipeline, using the preprocessing and a RandomForestRegressor.
    full_pipeline = Pipeline([
        ("preprocessing", preprocessing.set_output(transform="pandas")),
        ("drop",FeatureDropper(drop_names=columns_to_drop)),
        ("random_forest", RandomForestRegressor(random_state=42)),
    ])
    
    # Set up the parameter grid.
    # Note:
    #   - The key "preprocessing__geo__geo_sim__n_clusters" sets the number of clusters
    #     for the GeoSimilarityTransformer (assuming its step name is 'geo_sim' inside the 'geo' pipeline).
    #   - The key "preprocessing__geo__geo_sim__gamma" sets the gamma parameter used in rbf_kernel.
    #   - The key "random_forest__max_features" sets the random forest's max_features parameter.

    X = df.drop(["median_house_value"], axis=1).copy()
    y = df["median_house_value"].copy()
    # Set up GridSearchCV (using 3-fold CV and negative root mean squared error as scoring)

    # Choose the search method based on the passed argument.
    if search_type == "grid":
        param_grid = [
        {
            "preprocessing__geo__geo_sim__n_clusters": [13,14,15],
            "preprocessing__geo__geo_sim__gamma": [0.02,0.0528,0.08],
            "random_forest__n_estimators": [99],
            "random_forest__max_features": [0.18,0.23,0.3],
            "random_forest__max_depth": [36],
            "random_forest__min_samples_split": [5],
            "random_forest__min_samples_leaf": [1],
            "random_forest__bootstrap": [True]
        }
        ]
        search = GridSearchCV(full_pipeline, 
                              param_grid, 
                              cv=5,
                              scoring='neg_root_mean_squared_error', 
                              n_jobs=-1)
    elif search_type == "random":
        param_grid = {
            "preprocessing__geo__geo_sim__n_clusters": randint(low=3, high=18),
            "preprocessing__geo__geo_sim__gamma": loguniform(0.01, 10),
            "random_forest__n_estimators": randint(low=50, high=500),
            "random_forest__max_features": uniform(loc=0.2, scale=0.8),
            "random_forest__max_depth": [None] + list(randint(low=5, high=50).rvs(10)),  # Random depths
            "random_forest__min_samples_split": randint(low=2, high=20),
            "random_forest__min_samples_leaf": randint(low=1, high=10),
            "random_forest__bootstrap": [True, False],
        }

        search = RandomizedSearchCV(full_pipeline, 
                                    param_distributions=param_grid, 
                                    n_iter=50,  # Number of random combinations to try.
                                    cv=5,
                                    scoring='neg_root_mean_squared_error', 
                                    n_jobs=-1,
                                    random_state=42)
    else:
        raise ValueError("search_type must be either 'grid' or 'random'")
    
    
        # Create a timestamped folder for saving results
    now = datetime.now()
    folder_name = f"{search_type}_search_{now.strftime('%Y-%m-%d_%H-%M-%S')}"
    save_dir = Path("models") / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)
    search.fit(df, y)
    # Save the search object
    search_filename = save_dir / "search_object.pkl"
    joblib.dump(search, search_filename)
    
    # Save the CV results
    cv_results_df = pd.DataFrame(search.cv_results_)
    cv_results_df.sort_values("rank_test_score").to_csv(save_dir / "cv_results.csv", index=False)
    
    # Optionally save the best model
    best_model_filename = save_dir / "best_random_forest_model.pkl"
    joblib.dump(search.best_estimator_, best_model_filename)
    best_model = search.best_estimator_
    best_rmse = -search.best_score_  # Convert negative RMSE to positive
    
    return best_model, best_rmse

# Example usage:
if __name__ == "__main__":
    from config import load_config
    from data_ingestion import load_housing_data, split_data
    
    config = load_config()
    housing = load_housing_data(config)
    train_set, _ = split_data(housing, config)
    # In this example, we assume that housing contains the target "median_house_value"
    # which will be used for prediction. Here, we are using the entire dataset.
    # Perform hyperparameter tuning on the full pipeline.
    best_model, best_rmse = tune_full_pipeline(train_set,"random")
    
    print(f"Best RMSE from grid search: {best_rmse}")