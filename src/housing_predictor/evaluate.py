# src/housing_predictor/evaluate.py
from sklearn.metrics import root_mean_squared_error

def evaluate_model(model, X_test, y_test):
    """Evaluate a model using RMSE."""
    predictions = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, predictions)
    return rmse

if __name__ == "__main__":
    from config import load_config
    from data_ingestion import load_housing_data, split_data
    from data_processing import get_preprocessing_pipeline, prepare_data
    from train import train_random_forest
    config = load_config()
    housing = load_housing_data(config)
    train_set, test_set = split_data(housing, config)
    pipeline = get_preprocessing_pipeline()
    X_train, y_train = prepare_data(train_set, pipeline)
    X_test, y_test = prepare_data(test_set, pipeline)
    model, _ = train_random_forest(X_train, y_train, config)
    rmse = evaluate_model(model, X_test, y_test)
    print(f"Test RMSE: {rmse}")