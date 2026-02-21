# =============================================================================
# 6_predict.py — Making Predictions on New Customers
# =============================================================================
#
# CONCEPT: Model Inference / Prediction
# Once trained and saved, the model is loaded and used to predict on NEW,
# unseen data. This simulates the real production use case:
#   1. Load the saved model pipeline from disk
#   2. Prepare new customer data (same features as training)
#   3. Run model.predict() and model.predict_proba()
#   4. Interpret results for business decisions
#
# CONCEPT: The model pipeline automatically applies all preprocessing
# (imputation, scaling, encoding) before predicting.
# You don't need to manually preprocess new data!
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os

from config import BEST_MODEL_PATH, RANDOM_STATE


# ─── Load Model ───────────────────────────────────────────────────────────────
def load_model():
    """Load the trained model pipeline from disk."""
    model = joblib.load(BEST_MODEL_PATH)
    print(f"✅ Model loaded: {type(model.named_steps['classifier']).__name__}")
    return model


# ─── Feature Engineering (MUST match training) ────────────────────────────────
def apply_feature_engineering(df):
    """
    CONCEPT: Consistency Between Training and Inference
    The EXACT same feature engineering applied during training must be
    applied during inference. Any mismatch will cause wrong predictions.
    In production, this function is typically wrapped in the pipeline itself
    using a custom sklearn Transformer.
    """
    df = df.copy()
    df["avg_monthly_charge"] = (df["total_charges"] / (df["tenure_months"] + 1)).round(2)
    df["engagement_score"]   = df["num_products"] - df["support_calls"] - df["late_payments"]
    df["risk_score"]         = df["support_calls"] * 2 + df["late_payments"] * 3
    df["is_long_term"]       = (df["tenure_months"] >= 24).astype(int)
    df["is_monthly_contract"]= (df["contract_type"] == "Month-to-month").astype(int)
    df["high_charges"]       = (df["monthly_charges"] > 65).astype(int)  # approximate median
    return df


# ─── Predict Function ──────────────────────────────────────────────────────────
def predict_churn(model, customer_data, threshold=0.5):
    """
    Predict churn for one or more customers.

    Args:
        model: Trained sklearn Pipeline
        customer_data: pd.DataFrame with raw customer features
        threshold: Decision threshold (default 0.5, tune based on business needs)

    Returns:
        DataFrame with predictions and explanations
    """
    df = apply_feature_engineering(customer_data)

    proba = model.predict_proba(df)[:, 1]        # probability of churn
    pred  = (proba >= threshold).astype(int)     # binary prediction

    # Business interpretation
    def interpret(p):
        if p >= 0.75:   return "🔴 HIGH RISK"
        elif p >= 0.50: return "🟠 MEDIUM RISK"
        elif p >= 0.25: return "🟡 LOW RISK"
        else:           return "🟢 VERY LOW RISK"

    results = customer_data.copy()
    results["churn_probability"] = proba.round(4)
    results["churn_prediction"]  = pred
    results["risk_level"]        = [interpret(p) for p in proba]
    results["action_recommended"] = [
        "Immediate retention call + special offer" if p >= 0.75 else
        "Send retention email with discount"       if p >= 0.50 else
        "Monitor closely"                          if p >= 0.25 else
        "No action needed"
        for p in proba
    ]

    return results[["churn_probability", "churn_prediction", "risk_level", "action_recommended"]]


# ─── Create Sample New Customers ──────────────────────────────────────────────
def create_sample_customers():
    """
    Create realistic new customer profiles to demonstrate prediction.
    These simulate different customer archetypes.
    """
    customers = pd.DataFrame([
        {
            # Customer 1: Classic churn risk — short tenure, month-to-month, many complaints
            "customer_id": "NEW001", "gender": "Male", "age": 28,
            "has_partner": "No", "has_dependents": "No",
            "tenure_months": 3, "contract_type": "Month-to-month",
            "payment_method": "Electronic check", "internet_service": "Fiber optic",
            "num_products": 2, "monthly_charges": 95.5, "total_charges": 286.5,
            "support_calls": 6, "late_payments": 3
        },
        {
            # Customer 2: Low risk — long tenure, 2-year contract, no complaints
            "customer_id": "NEW002", "gender": "Female", "age": 45,
            "has_partner": "Yes", "has_dependents": "Yes",
            "tenure_months": 54, "contract_type": "Two year",
            "payment_method": "Bank transfer", "internet_service": "DSL",
            "num_products": 4, "monthly_charges": 62.0, "total_charges": 3348.0,
            "support_calls": 0, "late_payments": 0
        },
        {
            # Customer 3: Medium risk — medium tenure, 1-year contract, some issues
            "customer_id": "NEW003", "gender": "Male", "age": 35,
            "has_partner": "Yes", "has_dependents": "No",
            "tenure_months": 18, "contract_type": "One year",
            "payment_method": "Credit card", "internet_service": "Fiber optic",
            "num_products": 3, "monthly_charges": 78.0, "total_charges": 1404.0,
            "support_calls": 3, "late_payments": 1
        },
        {
            # Customer 4: Very high risk — new, disengaged, many red flags
            "customer_id": "NEW004", "gender": "Female", "age": 22,
            "has_partner": "No", "has_dependents": "No",
            "tenure_months": 1, "contract_type": "Month-to-month",
            "payment_method": "Electronic check", "internet_service": "Fiber optic",
            "num_products": 1, "monthly_charges": 89.0, "total_charges": 89.0,
            "support_calls": 8, "late_payments": 1
        },
        {
            # Customer 5: Loyal long-term customer
            "customer_id": "NEW005", "gender": "Male", "age": 58,
            "has_partner": "Yes", "has_dependents": "Yes",
            "tenure_months": 68, "contract_type": "Two year",
            "payment_method": "Bank transfer", "internet_service": "DSL",
            "num_products": 5, "monthly_charges": 75.0, "total_charges": 5100.0,
            "support_calls": 1, "late_payments": 0
        }
    ])
    return customers


# ─── Business Impact Calculation ──────────────────────────────────────────────
def calculate_business_impact(predictions_df, customer_data):
    """
    CONCEPT: Translating ML predictions into business value.
    This is crucial in interviews — always connect your model to real ROI.
    """
    print("\n" + "=" * 70)
    print("  BUSINESS IMPACT ANALYSIS")
    print("=" * 70)

    avg_monthly_revenue = customer_data["monthly_charges"].mean()
    avg_lifetime_months = customer_data["tenure_months"].mean()

    high_risk = (predictions_df["churn_prediction"] == 1).sum()
    avg_risk  = (predictions_df["churn_probability"].mean())

    print(f"\n  Customers analyzed:     {len(predictions_df)}")
    print(f"  Predicted to churn:     {high_risk} customers")
    print(f"  Avg churn probability:  {avg_risk:.1%}")
    print(f"\n  Avg monthly revenue:    ${avg_monthly_revenue:.2f}/customer")
    print(f"  At-risk monthly revenue: ${high_risk * avg_monthly_revenue:.2f}")
    print(f"\n  If retention offer saves 60% of at-risk customers:")
    saved = high_risk * 0.6
    saved_revenue = saved * avg_monthly_revenue * 12   # 12-month value
    print(f"    Customers saved:      {saved:.0f}")
    print(f"    Recovered revenue:    ${saved_revenue:,.0f} (annual)")
    print(f"\n  Business recommendation: Focus on HIGH RISK customers first!")


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "🔮 " * 20)
    print("     CHURN PREDICTION — NEW CUSTOMERS")
    print("🔮 " * 20 + "\n")

    model     = load_model()
    customers = create_sample_customers()

    print(f"\n📋 Predicting churn for {len(customers)} new customers...\n")

    # Default threshold
    results = predict_churn(model, customers, threshold=0.5)

    print("=" * 80)
    print("  PREDICTION RESULTS")
    print("=" * 80)
    for i, (_, cust) in enumerate(customers.iterrows()):
        pred = results.iloc[i]
        print(f"\n  Customer {cust['customer_id']}:")
        print(f"    Profile:    {cust['contract_type']}, {cust['tenure_months']} months, "
              f"${cust['monthly_charges']}/mo, {cust['support_calls']} support calls")
        print(f"    Churn Prob: {pred['churn_probability']:.1%}")
        print(f"    Risk Level: {pred['risk_level']}")
        print(f"    Action:     {pred['action_recommended']}")

    calculate_business_impact(results, customers)

    # ── Batch prediction example ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  BATCH PREDICTION SUMMARY TABLE")
    print("=" * 70)
    summary = customers[["customer_id", "tenure_months", "monthly_charges"]].copy()
    summary = pd.concat([summary.reset_index(drop=True), results.reset_index(drop=True)], axis=1)
    print(summary.to_string(index=False))

    print("\n✅ Prediction complete!")
    print("\nTo predict your own data:")
    print("  model = joblib.load('models/best_model.pkl')")
    print("  results = predict_churn(model, your_dataframe)")
