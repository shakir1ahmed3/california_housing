# src/housing_predictor/utils.py
from pathlib import Path
import matplotlib.pyplot as plt
import joblib

def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    """Save a matplotlib figure to reports/figures/."""
    path = Path("reports/figures") / f"{fig_id}.{fig_extension}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)

def save_model(model, filename):
    """Save a model to the models/ directory."""
    path = Path("models") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(filename):
    """Load a model from the models/ directory."""
    path = Path("models") / filename
    return joblib.load(path)