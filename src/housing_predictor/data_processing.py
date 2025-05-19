# src/housing_predictor/data_processing.py
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer, PowerTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.cluster import KMeans

class PowerTransformerWithNames(PowerTransformer):
    def __init__(self, name, **kwargs):
        super().__init__(**kwargs)
        self.name = name

    def get_feature_names_out(self, input_features=None):
        # Return a fixed name using the instance's name attribute.
        return [self.name]
# Custom transformer from notebook cell [168]
class StandardScalerClone(BaseEstimator, TransformerMixin):
    def __init__(self, with_mean=True):
        self.with_mean = with_mean

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        if self.with_mean:
            self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1  # Avoid division by zero
        return self

    def transform(self, X):
        X = np.asarray(X)
        if self.with_mean:
            X = X - self.mean_
        return X / self.scale_

    def inverse_transform(self, X):
        X = np.asarray(X)
        return X * self.scale_ + (self.mean_ if self.with_mean else 0)
    def get_feature_names_out_1(self, input_features=None):
        """
        Returns the output feature names.
        For a 1-to-1 transformer like a scaler,
        this is typically the input feature names.
        """
        # Scikit-learn transformers often use input_features if provided.
        # If not provided, they use feature_names_in_ from fit if available,
        # or generate default names.

        if input_features is not None:
            # If input names are provided, use them. Check length consistency if fitted.
            input_features = np.asarray(input_features, dtype=object)
            if hasattr(self, 'n_features_in_') and input_features.shape[0] != self.n_features_in_:
                 raise ValueError(f"input_features shape mismatch: Expected {self.n_features_in_}, got {input_features.shape[0]}")
            # Assuming input_features has the correct shape if provided
            return input_features
        elif hasattr(self, 'feature_names_in_') and self.feature_names_in_ is not None:
             # If no input names provided, but we saw names during fit, use those.
             return self.feature_names_in_
        elif hasattr(self, 'n_features_in_'):
             # If no input names and no names seen during fit, generate defaults (x0, x1...).
             # This case happens if fit was called on a numpy array and get_feature_names_out
             # is called without arguments.
             return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
             # If not fitted yet and no input names, we don't know the shape.
             # This case shouldn't ideally happen when called from a fitted pipeline/ColumnTransformer.
             # Raise an error or return an empty list depending on desired strictness.
             raise RuntimeError("This StandardScalerClone instance has not been fitted yet and no input_features were provided.")

def binning_transform(X):
    bin_edges=[0, 10, 20, 30, 40, 50, np.inf]
    arr = np.ravel(X)
    binned = np.digitize(arr, bins=bin_edges) - 1
    return binned.reshape(-1,1)

def ratio_transformer(X):
    X = np.asarray(X)
    return (X[:, 0] / X[:, 1]).reshape(-1, 1)
def ratio_name(function_transformer, feature_names_in):
    return ["ratio"]  # feature names out
def log_transformer(X):
    return np.log1p(X)
# Custom transformer to compute KMeans-based RBF similarities.
class GeoSimilarityTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=8, gamma=1, random_state=42):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None):
        """
        Here X is expected to be a numpy array with three columns:
          - columns 0 and 1: standardized latitude and longitude
          - column 2: sample weight (median_house_value)
        """
        X=np.asarray(X)
        coords = X[:, :2]
        # If available, use the third column as sample weights.
        sample_weights = X[:, 2] if X.shape[1] > 2 else None

        # Fit KMeans using sample_weights.
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, 
            random_state=self.random_state, 
            n_init=10
        )
        self.kmeans_.fit(coords, sample_weight=sample_weights)
        self.cluster_centers_ = self.kmeans_.cluster_centers_
        return self

    def transform(self, X):
        """
        Uses the trained cluster centers and returns RBF similarity features.
        The output is an array of shape (n_samples, n_clusters).
        """
        X=np.asarray(X)
        coords = X[:, :2]
        return rbf_kernel(coords, self.cluster_centers_, gamma=self.gamma)
    
    def get_feature_names_out(self, input_features=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]

def monkey_patch_get_signature_names_out():
    """Monkey patch some classes which did not handle get_feature_names_out()"""
    from sklearn.preprocessing import StandardScaler
    default_get_feature_names_out = StandardScaler.get_feature_names_out
    if not hasattr(StandardScalerClone, "get_feature_names_out"):
      print("Monkey-patching StandardScalerClone.get_feature_names_out()")
      StandardScalerClone.get_feature_names_out = default_get_feature_names_out

def get_preprocessing_pipeline():
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScalerClone())
    ])
    yj_ratio_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("ratio",FunctionTransformer(ratio_transformer, feature_names_out=ratio_name)),
        ("yj", PowerTransformerWithNames(method="yeo-johnson",name='ratio')) #yoe johnson transform
    ])
    
    log_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log",FunctionTransformer(np.log1p, feature_names_out="one-to-one")),       
        ("scaler", StandardScalerClone()),

    ])
    cat_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )

    age_pipeline=Pipeline([
        ("impute",  SimpleImputer(strategy="median")),
        ("bin",     FunctionTransformer(binning_transform,feature_names_out="one-to-one")),
        # no need for OrdinalEncoder here
    ])

    geo_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", ColumnTransformer([
            ("coords_scaler", StandardScaler(), [0, 1]),
            ("sample_weight", "passthrough", [2])
        ])),
        ("geo_sim", GeoSimilarityTransformer(n_clusters=8, gamma=1.0, random_state=42))
    ])

    preprocessing = ColumnTransformer([
        ("yi_bedrooms", yj_ratio_pipeline, ["total_bedrooms", "total_rooms"]),
        ("yj_people_per_house", yj_ratio_pipeline, ["population", "households"]),
        ("log", log_pipeline, ["total_rooms",  "median_income"]),
        ("bin",age_pipeline,['housing_median_age']),
        ("geo", geo_pipeline, ["latitude", "longitude","median_house_value"]),
        ("cat", cat_pipeline, ["ocean_proximity"]),
    ],
    remainder='drop')
    
    return preprocessing
def prepare_train_data(df, pipeline):
    """Fit the pipeline on the training data and transform it."""
    X = df.copy()
    y = df["median_house_value"].copy()

    X_prepared = pipeline.fit_transform(X)
    
    return X_prepared, y

def prepare_test_data(df, pipeline):
    """Transform the test data using a previously fitted pipeline."""
    X = df.copy()
    y = df["median_house_value"].copy()
    X_prepared = pipeline.transform(X)
    return X_prepared, y



if __name__ == "__main__":
    from data_ingestion import load_housing_data, split_data
    from config import load_config
    config = load_config()
    housing = load_housing_data(config)
    _,train_set = split_data(housing, config)
    monkey_patch_get_signature_names_out()
    pipeline = get_preprocessing_pipeline()
    X_prepared, y = prepare_train_data(train_set, pipeline)
    print(f"Prepared data shape: {X_prepared.shape}")
    print(f"Output Feature names: {pipeline.get_feature_names_out()}")