# California Housing Price Prediction: A Structured ML Project 🏡⚙️
[![Python Version](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Welcome! This project presents a comprehensive, end-to-end machine learning workflow for predicting median house prices in California districts. It's a practical, script-based implementation inspired by the **Chapter 2**, "End-to-End Machine Learning Project," from Aurélien Géron's **"Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow"** (3rd Edition).

The primary goal is to refactor the original notebook-based approach into a modular, production-ready Python project structure, often referred to as a "cookiecutter-style" layout. This practice project is an exercise in mastering ML project organization for clarity, reusability, and maintainability. It spans the entire ML lifecycle from data ingestion and exploratory analysis (EDA) to model training, evaluation, and persistence.


## 📂 Project Structure

The project follows a structured layout to organize different components:

```plaintext
california_housing/
│
├── .gitignore             # Specifies intentionally untracked files
├── LICENSE
├── README.md              
├── environment.yml        # Conda environment specification (for development)
├── environment.lock.yml   # Exact Conda environment (for reproducibility)
│
├── config/
│   └── config.yaml        # Configuration (paths, parameters, hyperparameters)
│
├── data/                  # (Gitignored) Stores raw, interim, and processed data
│   ├── raw/               # Original downloaded data (e.g., housing.tgz, housing.csv)
│   └── processed/         # (Optional) For cleaned/split data if saved explicitly
│
├── models/                # (Gitignored) Saved trained models and tuning artifacts
│   ├── random_forest_model.joblib
│   └── grid_search_YYYY-MM-DD_HH-MM-SS/ # Example folder for tuning results
│       ├── best_model.pkl
│       ├── cv_results.csv
│       └── search_object.pkl
│
├── notebooks/             # Jupyter notebooks for EDA, experimentation
│   └── EDA.ipynb          # Main Exploratory Data Analysis notebook
│   └── ...                # Other developmental notebooks
│
├── reports/               # (Gitignored) Generated outputs like figures, analysis
│   └── figures/           # Saved plots from EDA or evaluation
│
├── src/
│   └── housing_predictor/   # Main Python package for the project
│       ├── init.py
│       ├── config.py      # Loads and manages configuration
│       ├── data_ingestion.py # Data downloading and splitting logic
│       ├── data_processing.py # Preprocessing pipelines and custom transformers
│       ├── train.py       # Core model training logic
│       ├── fine_tune.py   # Hyperparameter tuning (e.g., GridSearchCV)
│       ├── evaluate.py    # Model evaluation logic
│       ├── predict.py     # Functions for making predictions with a trained model
│       └── utils.py       # Utility functions (e.g., saving models/figures)
│
└── scripts/               # Executable scripts for running pipeline stages
├── download_data.py   # Downloads the raw dataset
└── run_pipeline.py    # Main script to execute the ML workflow (preprocessing, training, eval)
```

## 🚀 Getting Started

Follow these steps to set up and run the project on your local machine.

### Prerequisites

* Conda (Miniconda or Anaconda)
* Git

### Setup Instructions

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[your-github-username]/[your-repo-name].git
    cd [your-repo-name]
    ```

2.  **Create and Activate the Conda Environment:**
    * **For exact reproduction (recommended for stability):** Use the `environment.lock.yml` file. This ensures you get the exact package versions used during development.
        ```bash
        conda env create -f environment.lock.yml
        conda activate housing_predictor_env # Or the name specified in your environment files
        ```
    * **For development (to get latest compatible packages based on `environment.yml`):**
        ```bash
        conda env create -f environment.yml
        conda activate housing_predictor_env # Or the name specified in your environment files
        ```
    *(The environment name is typically defined inside the `.yml` files, e.g., `name: homl3` or `name: housing_predictor_env`)*

3.  **(Optional) Set `PYTHONHASHSEED` for Max Reproducibility (as per Géron's book):**
    For certain operations, especially those involving sets or dicts in older Python versions or specific library uses, setting this environment variable *before* starting Python can ensure hash-based operations are deterministic.
    ```bash
    export PYTHONHASHSEED=0 # For Linux/macOS
    # set PYTHONHASHSEED=0 # For Windows command prompt
    # $env:PYTHONHASHSEED=0 # For PowerShell
    ```

### Key Dependencies

* Python (3.10 specified in your `environment.yml`)
* Pandas
* NumPy
* Scikit-Learn (1.3 specified)
* Matplotlib
* Joblib
* PyYAML
    (See `environment.yml` for the full list and specific versions.)

## 🛠️ Usage / How to Run

1.  **Download Data:**
    Ensure your Conda environment is activated. Then, from the project root directory:
    ```bash
    python scripts/download_data.py
    ```
    This will download the housing dataset into `data/raw/`.

2.  **Run the Full Machine Learning Pipeline:**
    Execute the main pipeline script. This script typically handles data loading, preprocessing, model training, and evaluation. You might need to specify parameters like the model type if the script is designed that way (check `scripts/run_pipeline.py -h` for options).
    ```bash
    python scripts/run_pipeline.py
    ```
    If it supports model selection (as in previous examples):
    ```bash
    python scripts/run_pipeline.py --model random_forest
    ```
    This should:
    * Load data.
    * Perform stratified splitting.
    * Apply the full preprocessing pipeline.
    * Train the specified model (or a default one).
    * Potentially run hyperparameter tuning if integrated into `run_pipeline.py` or via a separate script referencing `fine_tune.py`.
    * Evaluate the model on the test set (printing RMSE or other metrics).
    * Save the trained model (e.g., to `models/random_forest_model.joblib`) and any tuning artifacts (e.g., in `models/grid_search_.../`).

3.  **Exploratory Data Analysis (EDA):**
    Your EDA notebooks (e.g., `notebooks/EDA.ipynb`) can be run using Jupyter Lab or Jupyter Notebook from the activated Conda environment:
    ```bash
    jupyter lab
    ```
    Then navigate to the `notebooks/` directory and open the desired notebook.

## 📊 Core Workflow Implemented

This project meticulously follows the key steps from Chapter 2 of "Hands-On ML":
1.  **Data Ingestion:** Fetching the dataset.
2.  **Data Exploration (EDA):** Understanding structure, distributions, correlations, and geospatial patterns.
3.  **Stratified Splitting:** Ensuring representative train/test sets based on income categories.
4.  **Data Preprocessing & Feature Engineering:**
    * Handling missing values (`SimpleImputer`).
    * Encoding categorical features (`OneHotEncoder`).
    * Creating insightful features (e.g., rooms per household, bedrooms ratio, log transforms).
    * Advanced handling of geographical features (KMeans clustering, RBF similarity).
    * Feature scaling (`StandardScaler`).
    * Combining all steps into a unified `ColumnTransformer` and `Pipeline`.
5.  **Model Training:** Implementing and training various regression models.
6.  **Hyperparameter Tuning:** Using `GridSearchCV` or `RandomizedSearchCV` to find optimal model parameters.
7.  **Model Evaluation:** Robustly assessing model performance using Root Mean Squared Error (RMSE) and cross-validation.
8.  **Model Persistence:** Saving final models and tuning objects for later use or deployment.

## 💡 What You Can Learn

* Structuring a machine learning project professionally, moving beyond single notebooks.
* Implementing reproducible ML pipelines using Scikit-Learn and Conda environments.
* Best practices for data cleaning, feature engineering, and advanced preprocessing.
* Creating and using custom Scikit-Learn transformers.
* The practical application of stratified sampling, cross-validation, and hyperparameter tuning.
* Organizing code into a Python package (`src/housing_predictor`) for better maintainability.

## 🙏 Acknowledgments

- This repository is a script-based, cookiecutter-style re-organization of Chapter 2 (“End-to-End Machine Learning Project”) from  
  **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd Ed)** by Aurélien Géron (O’Reilly), originally published under the Apache 2.0 License.  
  All methodology, pipeline design, and conceptual content are © 2022 Aurélien Géron.

- The California Housing dataset is sourced from the StatLib repository and was first used in:  
  Pace, R. Kelley, and Ronald Barry. “Sparse spatial autoregressions.” _Statistics & Probability Letters_, 33(3): 291–297, 1997.

## 📝 License

All original code from Aurélien Géron and this repository’s modifications (conversion of notebook cells into `.py` modules, config-driven tooling, and the cookiecutter project structure) are released under the **Apache License 2.0**.  
See the [LICENSE](LICENSE) file for full details.  

---