# scripts/run_pipeline.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import argparse
from src.housing_predictor.config import load_config
from src.housing_predictor.data_ingestion import load_housing_data, split_data
from src.housing_predictor.data_processing import get_preprocessing_pipeline, prepare_train_data, prepare_test_data, monkey_patch_get_signature_names_out
from src.housing_predictor.train import train_linear_regression, train_random_forest
from src.housing_predictor.evaluate import evaluate_model
from src.housing_predictor.utils import save_model
from src.housing_predictor.fine_tune import tune_full_pipeline
def main(model_type,tune=False):
    config = load_config()
    housing = load_housing_data(config)
    train_set, test_set = split_data(housing, config)
    monkey_patch_get_signature_names_out()
    
    if tune:
        if model_type=="random_forest":
            model, train_rmse=tune_full_pipeline(train_set,"grid")
            X_test =test_set.copy() # X contains features AND target 'median_house_value'
            y_test = test_set["median_house_value"].copy()
        else:
            raise ValueError(f"Fine-tune is only implemented for:{"random_forest"}")
    else:
        pipeline = get_preprocessing_pipeline()
        X_train, y_train = prepare_train_data(train_set, pipeline)
        X_test, y_test = prepare_test_data(test_set, pipeline)
        if model_type == "linear":
            model, train_rmse = train_linear_regression(X_train, y_train, config)
        elif model_type == "random_forest":
            model, train_rmse = train_random_forest(X_train, y_train, config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    test_rmse = evaluate_model(model, X_test, y_test)
    print(f"Training RMSE: {train_rmse:.2f}, Test RMSE: {test_rmse:.2f}")
    save_model(model, f"{model_type}_model.joblib")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the housing prediction pipeline.")
    parser.add_argument("--model", type=str, default="random_forest",
                        choices=["linear", "random_forest"],
                        help="Model type to train")
    
    parser.add_argument("--tune", action="store_true", help="Perform hyperparameter tuning")
    args = parser.parse_args()
    main(args.model, args.tune)