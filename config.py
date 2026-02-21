# =============================================================================
# config.py — Centralized Configuration
# =============================================================================
# CONCEPT: Centralizing all settings in one file makes experiments easy.
# Change hyperparameters, paths, or seeds here without hunting through code.

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
EDA_PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "eda_plots")
EVAL_PLOTS_DIR  = os.path.join(OUTPUTS_DIR, "evaluation_plots")

RAW_DATA_PATH       = os.path.join(DATA_DIR, "raw_data.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_data.csv")
BEST_MODEL_PATH     = os.path.join(MODELS_DIR, "best_model.pkl")
PREPROCESSOR_PATH   = os.path.join(MODELS_DIR, "preprocessor.pkl")

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, EDA_PLOTS_DIR, EVAL_PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ─── Data Settings ────────────────────────────────────────────────────────────
RANDOM_STATE    = 42          # Seed for reproducibility
N_SAMPLES       = 5000        # Total synthetic samples
CHURN_RATE      = 0.27        # ~27% churn (realistic class imbalance)
TARGET_COLUMN   = "churn"

# ─── Features ─────────────────────────────────────────────────────────────────
NUMERICAL_FEATURES = [
    "age", "tenure_months", "monthly_charges", "total_charges",
    "num_products", "support_calls", "late_payments"
]

CATEGORICAL_FEATURES = [
    "gender", "contract_type", "payment_method",
    "internet_service", "has_partner", "has_dependents"
]

# ─── Split Settings ───────────────────────────────────────────────────────────
TEST_SIZE       = 0.20   # 20% held out as final test set
VAL_SIZE        = 0.10   # 10% of remaining as validation
CV_FOLDS        = 5      # K-Fold cross-validation

# ─── Model Hyperparameter Grids (for GridSearchCV) ───────────────────────────
PARAM_GRIDS = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__solver": ["lbfgs", "liblinear"]
    },
    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_split": [2, 5]
    },
    "Gradient Boosting": {
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 5]
    }
}
