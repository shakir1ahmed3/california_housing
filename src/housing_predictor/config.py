# src/housing_predictor/config.py
import yaml
from pathlib import Path

def load_config(config_path="config/config.yaml"):
    """Load configuration from a YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

# Example usage (not executed here)
if __name__ == "__main__":
    config = load_config()
    print(config)