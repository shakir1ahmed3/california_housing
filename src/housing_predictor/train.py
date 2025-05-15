# src/housing_predictor/train.py
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

def train_linear_regression(X, y, config):
    """Train a Linear Regression model."""
    model = LinearRegression()
    model.fit(X, y)
    scores = cross_val_score(
        model, X, y, scoring="neg_root_mean_squared_error",
        cv=10, n_jobs=-1
    )
    return model, -scores.mean()

def train_random_forest(X, y, config):
    """Train a Random Forest model."""
    model = RandomForestRegressor(random_state=config["random_state"])
    model.fit(X, y)
    scores = cross_val_score(
        model, X, y, scoring="neg_root_mean_squared_error",
        cv=10, n_jobs=-1
    )
    return model, -scores.mean()

if __name__ == "__main__":
    from config import load_config
    from data_ingestion import load_housing_data, split_data
    from data_processing import get_preprocessing_pipeline, prepare_data
    config = load_config()
    housing = load_housing_data(config)
    train_set, _ = split_data(housing, config)
    pipeline = get_preprocessing_pipeline()
    X, y = prepare_data(train_set, pipeline)
    model, rmse = train_random_forest(X, y, config)
    print(f"Random Forest RMSE: {rmse}")