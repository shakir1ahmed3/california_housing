# src/housing_predictor/predict.py
def make_predictions(model, X_new):
    """Make predictions with a trained model."""
    return model.predict(X_new)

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
    X_test, _ = prepare_data(test_set, pipeline)
    model, _ = train_random_forest(X_train, y_train, config)
    predictions = make_predictions(model, X_test[:5])
    print(f"Sample predictions: {predictions}")
    