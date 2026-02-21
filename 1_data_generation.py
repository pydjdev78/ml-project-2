# =============================================================================
# 1_data_generation.py — Synthetic Dataset Creation
# =============================================================================
#
# CONCEPT: Data Collection / Dataset Creation
# In real projects you'd get data from databases, APIs, CSV files, or web
# scraping. Here we generate a realistic synthetic telecom customer dataset.
#
# Dataset: Telecom Customer Churn
# Goal: Predict whether a customer will leave (churn = 1) or stay (churn = 0)
# =============================================================================

import numpy as np
import pandas as pd
from config import RAW_DATA_PATH, RANDOM_STATE, N_SAMPLES, CHURN_RATE

def generate_customer_data(n_samples=N_SAMPLES, churn_rate=CHURN_RATE, seed=RANDOM_STATE):
    """
    Generate a synthetic but realistic telecom customer dataset.
    We bake in real-world patterns so ML models can actually learn from it.
    """
    rng = np.random.RandomState(seed)

    print(f"[1/3] Generating {n_samples} customer records...")

    # ── Churn flag (our target variable) ──────────────────────────────────────
    # CONCEPT: Class Imbalance — In real churn datasets, far fewer customers
    # churn (10–30%). This imbalance must be handled during modelling.
    churn = rng.binomial(1, churn_rate, n_samples)

    # ── Demographics ──────────────────────────────────────────────────────────
    gender          = rng.choice(["Male", "Female"], n_samples)
    age             = rng.randint(18, 75, n_samples)
    has_partner     = rng.choice(["Yes", "No"], n_samples, p=[0.5, 0.5])
    has_dependents  = rng.choice(["Yes", "No"], n_samples, p=[0.3, 0.7])

    # ── Account Info ──────────────────────────────────────────────────────────
    # Churners tend to have shorter tenure (they leave early)
    tenure_months = np.where(
        churn == 1,
        rng.randint(1, 36, n_samples),     # churners: 1–36 months
        rng.randint(6, 72, n_samples)      # loyal: 6–72 months
    )

    contract_type = np.where(
        churn == 1,
        rng.choice(["Month-to-month", "One year"], n_samples, p=[0.75, 0.25]),
        rng.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[0.3, 0.35, 0.35])
    )

    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n_samples, p=[0.35, 0.22, 0.22, 0.21]
    )

    # ── Services ──────────────────────────────────────────────────────────────
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        n_samples, p=[0.35, 0.44, 0.21]
    )
    num_products = rng.randint(1, 6, n_samples)

    # ── Billing ───────────────────────────────────────────────────────────────
    # Churners tend to have higher monthly charges
    base_charge = np.where(internet_service == "Fiber optic", 80, 50)
    monthly_charges = (
        base_charge
        + num_products * 5
        + rng.normal(0, 10, n_samples)
        + churn * rng.uniform(5, 20, n_samples)   # churners pay more
    ).clip(20, 150).round(2)

    total_charges = (monthly_charges * tenure_months + rng.normal(0, 50, n_samples)).clip(0).round(2)

    # ── Behavior Signals ──────────────────────────────────────────────────────
    # Support calls and late payments are strong churn indicators
    support_calls = np.where(
        churn == 1,
        rng.poisson(4, n_samples),    # churners call more
        rng.poisson(1, n_samples)
    ).clip(0, 10)

    late_payments = np.where(
        churn == 1,
        rng.poisson(3, n_samples),    # churners pay late more
        rng.poisson(0.5, n_samples)
    ).clip(0, 10)

    # ── Introduce Realistic Messiness ─────────────────────────────────────────
    # CONCEPT: Real-world data is never clean. We add:
    #   1. Missing values (NaN)  2. Outliers  3. Noisy duplicates

    print("[2/3] Adding real-world messiness (missing values, outliers)...")

    df = pd.DataFrame({
        "customer_id"     : [f"CUST{str(i).zfill(5)}" for i in range(n_samples)],
        "gender"          : gender,
        "age"             : age,
        "has_partner"     : has_partner,
        "has_dependents"  : has_dependents,
        "tenure_months"   : tenure_months,
        "contract_type"   : contract_type,
        "payment_method"  : payment_method,
        "internet_service": internet_service,
        "num_products"    : num_products,
        "monthly_charges" : monthly_charges,
        "total_charges"   : total_charges,
        "support_calls"   : support_calls,
        "late_payments"   : late_payments,
        "churn"           : churn
    })

    # Introduce ~5% missing values in selected columns
    for col in ["total_charges", "monthly_charges", "support_calls"]:
        mask = rng.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    # Introduce ~2% outliers (data entry errors)
    outlier_idx = rng.choice(n_samples, size=int(0.02 * n_samples), replace=False)
    df.loc[outlier_idx[:len(outlier_idx)//2], "monthly_charges"] = rng.uniform(200, 500, len(outlier_idx)//2)
    df.loc[outlier_idx[len(outlier_idx)//2:], "age"] = rng.randint(100, 130, len(outlier_idx) - len(outlier_idx)//2)

    # Introduce 1% duplicate rows (common in raw data)
    dup_rows = df.sample(n=int(0.01 * n_samples), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    print(f"[3/3] Saving dataset to {RAW_DATA_PATH}")
    df.to_csv(RAW_DATA_PATH, index=False)

    print(f"\n✅ Dataset created: {len(df)} rows × {len(df.columns)} columns")
    print(f"   Churn rate: {df['churn'].mean():.1%}")
    print(f"   Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"   Duplicates: {df.duplicated().sum()}")

    return df


if __name__ == "__main__":
    df = generate_customer_data()
    print("\n📊 First 5 rows:")
    print(df.head())
    print("\n📋 Data types:")
    print(df.dtypes)
    print("\n📈 Statistical summary:")
    print(df.describe())
