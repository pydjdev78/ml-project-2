# =============================================================================
# 3_feature_engineering.py — Data Cleaning, Preprocessing & Feature Engineering
# =============================================================================
#
# CONCEPT: "Garbage in, garbage out" — the quality of your features directly
# determines model performance. This step transforms raw data into a clean,
# model-ready form.
#
# Steps covered:
#   1. Remove duplicates
#   2. Handle missing values (imputation)
#   3. Handle outliers (clipping/capping)
#   4. Feature Engineering (create new meaningful features)
#   5. Encode categorical variables
#   6. Feature Scaling (normalization/standardization)
#   7. Build an sklearn Pipeline (reusable and prevents data leakage)
#   8. Save the preprocessing pipeline
#
# ⚠️  KEY CONCEPT — Data Leakage:
#     NEVER fit your scaler/imputer on the full dataset before splitting.
#     If you do, test data information "leaks" into your training,
#     making your evaluation results unrealistically optimistic.
#     Always fit transformers on TRAINING data only, then apply to test.
#     sklearn Pipelines handle this automatically!
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH, PREPROCESSOR_PATH,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE
)


# ─── Step 1: Load Raw Data ─────────────────────────────────────────────────────
def load_raw_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"✅ Loaded raw data: {df.shape}")
    return df


# ─── Step 2: Remove Duplicates ─────────────────────────────────────────────────
def remove_duplicates(df):
    """
    CONCEPT: Duplicate rows can bias the model toward certain patterns.
    Always remove them unless duplicates are meaningful in your domain.
    """
    before = len(df)
    df = df.drop_duplicates()
    print(f"🗑️  Duplicates removed: {before - len(df)} rows ({before} → {len(df)})")
    return df


# ─── Step 3: Handle Outliers ───────────────────────────────────────────────────
def handle_outliers(df):
    """
    CONCEPT: Outlier Treatment
    Strategy: Capping (Winsorization) — cap values at a reasonable percentile
    instead of removing them. This retains data volume.

    Other strategies:
    - Log transformation: log(x) compresses large values
    - Z-score filtering: remove rows where z-score > 3
    - IQR capping: cap at Q1-1.5*IQR and Q3+1.5*IQR
    """
    # Cap age at realistic bounds
    df["age"] = df["age"].clip(18, 90)

    # Cap monthly charges at 99th percentile
    charge_cap = df["monthly_charges"].quantile(0.99)
    df["monthly_charges"] = df["monthly_charges"].clip(upper=charge_cap)

    # Cap support calls and late payments
    df["support_calls"] = df["support_calls"].clip(0, 10)
    df["late_payments"]  = df["late_payments"].clip(0, 10)

    print(f"✂️  Outliers capped: age (≤90), monthly_charges (≤{charge_cap:.2f}), calls, payments")
    return df


# ─── Step 4: Feature Engineering ──────────────────────────────────────────────
def feature_engineering(df):
    """
    CONCEPT: Feature Engineering
    Create new, more informative features from existing ones.
    Good features make the model's job MUCH easier.

    This is where domain knowledge matters most. You think:
    "What combinations of raw data would indicate churn risk?"
    """
    # Charge per month relative to tenure (value perception)
    df["avg_monthly_charge"] = (df["total_charges"] / (df["tenure_months"] + 1)).round(2)

    # Customer engagement: more products → more invested → less likely to churn
    df["engagement_score"] = df["num_products"] - df["support_calls"] - df["late_payments"]

    # Risk score: combination of behavioral red flags
    df["risk_score"] = df["support_calls"] * 2 + df["late_payments"] * 3

    # Is the customer a long-term customer?
    df["is_long_term"] = (df["tenure_months"] >= 24).astype(int)

    # Month-to-month contract (highest churn risk)
    df["is_monthly_contract"] = (df["contract_type"] == "Month-to-month").astype(int)

    # High charges flag
    charge_median = df["monthly_charges"].median()
    df["high_charges"] = (df["monthly_charges"] > charge_median).astype(int)

    print(f"🔧 New features created: avg_monthly_charge, engagement_score, "
          f"risk_score, is_long_term, is_monthly_contract, high_charges")
    return df


# ─── Step 5: Build sklearn Preprocessing Pipeline ─────────────────────────────
def build_preprocessor(numerical_features, categorical_features):
    """
    CONCEPT: sklearn Pipeline
    A Pipeline chains multiple transformations together and applies them
    sequentially. Benefits:
    1. Prevents data leakage (fit on train, transform test)
    2. Makes code cleaner and reproducible
    3. Easy to save and reload for production

    CONCEPT: ColumnTransformer
    Applies different transformations to different columns simultaneously.

    CONCEPT: Imputation
    Filling in missing values. Strategies:
    - mean/median: for numerical (median is robust to outliers)
    - most_frequent (mode): for categorical
    - constant: fill with a fixed value like 0 or 'Unknown'

    CONCEPT: StandardScaler
    Transforms features to have mean=0 and std=1.
    Formula: z = (x - mean) / std
    IMPORTANT: Only for algorithms sensitive to scale (Logistic Regression, SVM, KNN).
    Tree-based models (Random Forest, GBM) don't need scaling.

    CONCEPT: OneHotEncoder
    Converts categorical text → binary columns.
    E.g., "contract_type" with [Monthly, Yearly, Two-year]
    → is_Monthly, is_Yearly, is_Two-year (each 0 or 1)
    drop="first" removes one category to avoid multicollinearity.
    """

    # Numerical pipeline: impute → scale
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),   # fill NaN with median
        ("scaler",  StandardScaler())                    # normalize to mean=0, std=1
    ])

    # Categorical pipeline: impute → encode
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),  # fill NaN with mode
        ("encoder", OneHotEncoder(handle_unknown="ignore",     # OHE encoding
                                  drop="first",                # avoid dummy variable trap
                                  sparse_output=False))
    ])

    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ], remainder="drop")   # drop columns not listed (like customer_id)

    return preprocessor


# ─── Step 6: Split Data ────────────────────────────────────────────────────────
def split_data(df):
    """
    CONCEPT: Train / Validation / Test Split
    Why THREE splits?
    - TRAIN (70%): Model learns from this data
    - VALIDATION (10%): Tune hyperparameters, compare models (don't cheat!)
    - TEST (20%): Final, honest evaluation — touch this ONLY at the very end

    CONCEPT: Stratified Split
    With imbalanced classes, random splitting might give lopsided folds.
    Stratified splitting preserves the class ratio in each split.
    E.g., if 27% churn overall, each split will have ~27% churn.
    """
    X = df.drop(columns=[TARGET_COLUMN, "customer_id"], errors="ignore")
    y = df[TARGET_COLUMN]

    # First split: 80% temp, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y              # preserve class balance in each split!
    )

    # Second split: 10% val from remaining 80%
    val_fraction = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_fraction,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print(f"\n✂️  Data Split (Stratified):")
    print(f"   Train:      {X_train.shape[0]:,} samples ({X_train.shape[0]/len(df):.0%})  |  Churn rate: {y_train.mean():.1%}")
    print(f"   Validation: {X_val.shape[0]:,} samples ({X_val.shape[0]/len(df):.0%})  |  Churn rate: {y_val.mean():.1%}")
    print(f"   Test:       {X_test.shape[0]:,} samples ({X_test.shape[0]/len(df):.0%})  |  Churn rate: {y_test.mean():.1%}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "⚙️  " * 20)
    print("     FEATURE ENGINEERING & PREPROCESSING")
    print("⚙️  " * 20 + "\n")

    # Load and clean data
    df = load_raw_data()
    df = remove_duplicates(df)
    df = handle_outliers(df)
    df = feature_engineering(df)

    # Save processed data for inspection
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\n💾 Processed data saved: {PROCESSED_DATA_PATH}")
    print(f"   Shape: {df.shape}")
    print(f"   New features added: {df.shape[1] - 15}")  # 15 = original columns

    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Define all feature columns (original + engineered)
    all_numerical = NUMERICAL_FEATURES + [
        "avg_monthly_charge", "engagement_score", "risk_score",
        "is_long_term", "is_monthly_contract", "high_charges"
    ]

    # Build and fit preprocessor (FIT ON TRAIN ONLY!)
    print(f"\n🔨 Building preprocessing pipeline...")
    preprocessor = build_preprocessor(all_numerical, CATEGORICAL_FEATURES)
    preprocessor.fit(X_train)   # ← ONLY on training data

    # Save the fitted preprocessor for later use
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"💾 Preprocessor saved: {PREPROCESSOR_PATH}")

    # Transform all splits
    X_train_proc = preprocessor.transform(X_train)
    X_val_proc   = preprocessor.transform(X_val)
    X_test_proc  = preprocessor.transform(X_test)

    # Get feature names after OHE
    ohe = preprocessor.named_transformers_["cat"]["encoder"]
    cat_feature_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = all_numerical + cat_feature_names

    print(f"\n📐 Final Feature Space: {X_train_proc.shape[1]} features")
    print(f"   Numerical: {len(all_numerical)}")
    print(f"   Categorical (after OHE): {len(cat_feature_names)}")
    print(f"\n   Features: {all_feature_names}")
    print(f"\n   X_train processed shape: {X_train_proc.shape}")
    print(f"   X_val   processed shape: {X_val_proc.shape}")
    print(f"   X_test  processed shape: {X_test_proc.shape}")

    print("\n✅ Preprocessing complete! Ready for model training.")
