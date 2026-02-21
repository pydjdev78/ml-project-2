# =============================================================================
# 4_model_training.py — Model Training, Cross-Validation & Hyperparameter Tuning
# =============================================================================
#
# CONCEPTS COVERED:
#   1. Multiple ML Algorithms (5 models)
#   2. Handling Class Imbalance (class_weight='balanced')
#   3. sklearn Pipelines (preprocessing + model in one object)
#   4. K-Fold Cross-Validation
#   5. Hyperparameter Tuning with GridSearchCV
#   6. Model Comparison
#   7. Model Saving with joblib
#
# ALGORITHM OVERVIEW:
# ┌─────────────────────────────┬──────────────────────────────────────────────┐
# │ Model                       │ Description                                  │
# ├─────────────────────────────┼──────────────────────────────────────────────┤
# │ Logistic Regression         │ Linear model; fast; interpretable; baseline  │
# │ Decision Tree               │ Tree rules; highly interpretable; can overfit│
# │ Random Forest               │ Many trees (bagging); robust; good for tables│
# │ Gradient Boosting           │ Trees built sequentially; often best for     │
# │                             │ tabular data                                 │
# │ Support Vector Machine      │ Finds optimal decision boundary (hyperplane) │
# └─────────────────────────────┴──────────────────────────────────────────────┘
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
)

# --- Models ---
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report
)

from config import (
    PROCESSED_DATA_PATH, BEST_MODEL_PATH, PREPROCESSOR_PATH,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE, CV_FOLDS
)


# ─── Feature list (original + engineered from step 3) ─────────────────────────
ALL_NUMERICAL = NUMERICAL_FEATURES + [
    "avg_monthly_charge", "engagement_score", "risk_score",
    "is_long_term", "is_monthly_contract", "high_charges"
]


# ─── Preprocessing Pipeline Builder ───────────────────────────────────────────
def build_preprocessor():
    """
    CONCEPT: We rebuild the preprocessor here so it can be embedded INSIDE
    each model pipeline. This prevents data leakage during cross-validation:
    each fold fits the scaler ONLY on that fold's training portion.
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, ALL_NUMERICAL),
        ("cat", cat_pipe, CATEGORICAL_FEATURES)
    ])


# ─── Load and Prepare Data ────────────────────────────────────────────────────
def load_and_split():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df.drop(columns=[TARGET_COLUMN, "customer_id"], errors="ignore")
    y = df[TARGET_COLUMN]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"✅ Data loaded: train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─── Define Models ────────────────────────────────────────────────────────────
def get_models():
    """
    CONCEPT: class_weight='balanced'
    When classes are imbalanced (27% churn vs 73% no churn), the model tends
    to predict the majority class all the time. Setting class_weight='balanced'
    makes sklearn automatically calculate weights:
        weight_for_class_i = n_samples / (n_classes * count_class_i)
    This penalizes the model MORE for getting minority class wrong.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight="balanced"   # handle imbalance!
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=20,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1                  # use all CPU cores
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=RANDOM_STATE
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            probability=True,          # needed for predict_proba() / ROC-AUC
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )
    }
    return models


# ─── K-Fold Cross Validation ──────────────────────────────────────────────────
def cross_validate_models(models, X_train, y_train):
    """
    CONCEPT: K-Fold Cross-Validation
    Instead of a single train/val split (which depends on luck of the split),
    K-Fold splits data into K equal folds and runs K experiments:
    - Experiment 1: fold 1 = val, folds 2-5 = train
    - Experiment 2: fold 2 = val, folds 1,3,4,5 = train
    - ... and so on

    Result: K performance scores → take mean and std for reliable estimate.
    High std → model is sensitive to data splits (unstable).

    CONCEPT: StratifiedKFold
    Same as KFold but each fold preserves the target class ratio.
    Always use this for classification problems!

    CONCEPT: Scoring Metric for Imbalanced Data
    Using "accuracy" would be misleading. We use "roc_auc" which measures
    the model's ability to rank positive examples above negative ones.
    ROC-AUC = 0.5 → random guessing, ROC-AUC = 1.0 → perfect model
    """
    print("\n" + "=" * 65)
    print("  K-FOLD CROSS-VALIDATION (5 folds, metric=ROC-AUC)")
    print("=" * 65)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, clf in models.items():
        # Build a full pipeline: preprocessing + classifier
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier",   clf)
        ])

        start = time.time()
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1
        )
        elapsed = time.time() - start

        cv_results[name] = {
            "mean_auc": scores.mean(),
            "std_auc":  scores.std(),
            "scores":   scores,
            "time":     elapsed
        }

        print(f"\n  {name}:")
        print(f"    Fold AUCs:  {[f'{s:.3f}' for s in scores]}")
        print(f"    Mean AUC:   {scores.mean():.4f} ± {scores.std():.4f}")
        print(f"    Time:       {elapsed:.1f}s")

    # Sort by mean AUC
    best_cv = sorted(cv_results.items(), key=lambda x: x[1]["mean_auc"], reverse=True)
    print(f"\n🏆 Best CV Model: {best_cv[0][0]} (AUC={best_cv[0][1]['mean_auc']:.4f})")

    return cv_results


# ─── Validation Set Evaluation ────────────────────────────────────────────────
def evaluate_on_validation(models, X_train, y_train, X_val, y_val):
    """
    Train each model on full training set, evaluate on validation set.
    This is a quick comparison before expensive hyperparameter tuning.
    """
    print("\n" + "=" * 65)
    print("  VALIDATION SET PERFORMANCE")
    print("=" * 65)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    print("-" * 60)

    val_results = {}
    trained_pipelines = {}

    for name, clf in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier",   clf)
        ])
        pipeline.fit(X_train, y_train)
        y_pred     = pipeline.predict(X_val)
        y_proba    = pipeline.predict_proba(X_val)[:, 1]

        acc  = accuracy_score(y_val, y_pred)
        f1   = f1_score(y_val, y_pred)
        auc  = roc_auc_score(y_val, y_proba)

        val_results[name] = {"accuracy": acc, "f1": f1, "auc": auc}
        trained_pipelines[name] = pipeline

        print(f"  {name:<23} {acc:>10.4f} {f1:>10.4f} {auc:>10.4f}")

    return val_results, trained_pipelines


# ─── Hyperparameter Tuning (GridSearchCV) ─────────────────────────────────────
def hyperparameter_tuning(X_train, y_train):
    """
    CONCEPT: Hyperparameter Tuning
    Model hyperparameters (like learning_rate, max_depth, C) are NOT learned
    during training — you set them before training. Finding the best values
    is called hyperparameter tuning.

    CONCEPT: GridSearchCV
    Tries ALL combinations of hyperparameters specified in a grid.
    E.g., if learning_rate=[0.01, 0.1] and max_depth=[3, 5],
    it tries 4 combinations: (0.01,3), (0.01,5), (0.1,3), (0.1,5).
    Each combination is evaluated with K-Fold CV.

    CONCEPT: RandomizedSearchCV (alternative)
    When the grid is large, GridSearchCV is slow. RandomizedSearchCV samples
    a random subset of combinations — faster but slightly less exhaustive.

    We tune Random Forest and Gradient Boosting (top performers typically).
    """
    print("\n" + "=" * 65)
    print("  HYPERPARAMETER TUNING (GridSearchCV)")
    print("=" * 65)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    tuning_results = {}

    # ── Tune Random Forest ────────────────────────────────────────────────────
    print("\n🔧 Tuning Random Forest...")
    rf_param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth":    [5, 10, None],
        "classifier__min_samples_split": [2, 10]
    }
    rf_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        ))
    ])
    rf_gs = GridSearchCV(
        rf_pipeline, rf_param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1, verbose=0
    )
    rf_gs.fit(X_train, y_train)
    tuning_results["Random Forest"] = rf_gs
    print(f"  Best params:   {rf_gs.best_params_}")
    print(f"  Best CV AUC:   {rf_gs.best_score_:.4f}")

    # ── Tune Gradient Boosting ────────────────────────────────────────────────
    print("\n🔧 Tuning Gradient Boosting...")
    gb_param_grid = {
        "classifier__n_estimators":  [100, 200],
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__max_depth":     [3, 5]
    }
    gb_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ])
    gb_gs = GridSearchCV(
        gb_pipeline, gb_param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1, verbose=0
    )
    gb_gs.fit(X_train, y_train)
    tuning_results["Gradient Boosting"] = gb_gs
    print(f"  Best params:   {gb_gs.best_params_}")
    print(f"  Best CV AUC:   {gb_gs.best_score_:.4f}")

    # ── Tune Logistic Regression ──────────────────────────────────────────────
    print("\n🔧 Tuning Logistic Regression...")
    lr_param_grid = {
        "classifier__C":      [0.01, 0.1, 1.0, 10.0],
        "classifier__solver": ["lbfgs", "liblinear"]
    }
    lr_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ))
    ])
    lr_gs = GridSearchCV(
        lr_pipeline, lr_param_grid,
        cv=cv, scoring="roc_auc",
        n_jobs=-1, verbose=0
    )
    lr_gs.fit(X_train, y_train)
    tuning_results["Logistic Regression"] = lr_gs
    print(f"  Best params:   {lr_gs.best_params_}")
    print(f"  Best CV AUC:   {lr_gs.best_score_:.4f}")

    # Summary
    print("\n📊 Tuning Summary:")
    print(f"{'Model':<25} {'Best CV AUC':>12}")
    print("-" * 40)
    for name, gs in sorted(tuning_results.items(), key=lambda x: x[1].best_score_, reverse=True):
        print(f"  {name:<23} {gs.best_score_:>12.4f}")

    return tuning_results


# ─── Select and Save Best Model ───────────────────────────────────────────────
def select_and_save_best(tuning_results, X_val, y_val):
    """
    Select the best-tuned model based on validation AUC, then save it.

    CONCEPT: Model Persistence with joblib
    joblib serializes (pickles) the entire pipeline object to disk.
    In production, you load this file instead of retraining every time.
    """
    print("\n" + "=" * 65)
    print("  SELECTING BEST MODEL")
    print("=" * 65)

    best_name, best_score, best_model = None, 0, None

    for name, gs in tuning_results.items():
        y_proba = gs.best_estimator_.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, y_proba)
        print(f"  {name:<25} → Validation AUC: {val_auc:.4f}")

        if val_auc > best_score:
            best_score = val_auc
            best_name  = name
            best_model = gs.best_estimator_

    print(f"\n🏆 BEST MODEL: {best_name} (Validation AUC = {best_score:.4f})")

    # Save best model
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"💾 Best model saved: {BEST_MODEL_PATH}")

    # Save metadata
    metadata = {
        "model_name": best_name,
        "validation_auc": best_score,
        "numerical_features": ALL_NUMERICAL,
        "categorical_features": CATEGORICAL_FEATURES
    }
    joblib.dump(metadata, BEST_MODEL_PATH.replace(".pkl", "_metadata.pkl"))

    return best_name, best_model


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "🤖 " * 20)
    print("     MODEL TRAINING & HYPERPARAMETER TUNING")
    print("🤖 " * 20 + "\n")

    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
    models = get_models()

    # Step 1: Cross-Validation (compare all models)
    cv_results = cross_validate_models(models, X_train, y_train)

    # Step 2: Quick validation set comparison
    val_results, trained_pipelines = evaluate_on_validation(
        models, X_train, y_train, X_val, y_val
    )

    # Step 3: Hyperparameter tuning on top models
    print("\n⏳ Starting hyperparameter tuning (this may take 2–5 minutes)...")
    tuning_results = hyperparameter_tuning(X_train, y_train)

    # Step 4: Select and save best model
    best_name, best_model = select_and_save_best(tuning_results, X_val, y_val)

    print(f"\n✅ Model training complete!")
    print(f"   Best model: {best_name}")
    print(f"   Saved to:   {BEST_MODEL_PATH}")
    print(f"\n   → Run 5_evaluation.py for full evaluation on test set")
