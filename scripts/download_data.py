# scripts/download_data.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

import os
from housing_predictor.config import load_config
from housing_predictor.data_ingestion import load_housing_data

if __name__ == "__main__":
    config = load_config()
    housing = load_housing_data(config)
    print(f"Data downloaded and loaded with {len(housing)} rows.")