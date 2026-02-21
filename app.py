# =============================================================================
# app.py — Flask REST API Deployment
# =============================================================================
#
# CONCEPT: Model Deployment
# A trained model is only useful if it can be used in production. The most
# common way to deploy ML models is as a REST API:
#   - Frontend / mobile apps send a POST request with customer data
#   - The API loads the model, runs prediction, returns JSON response
#   - Other services can consume predictions without knowing anything about ML
#
# CONCEPT: REST API Endpoints
# - GET  /health      → Check if API is running
# - GET  /model-info  → Get model metadata
# - POST /predict     → Predict for a single customer
# - POST /predict-batch → Predict for multiple customers
#
# How to test:
#   python app.py
#   # Then in another terminal:
#   curl http://localhost:5000/health
#   curl -X POST http://localhost:5000/predict \
#        -H "Content-Type: application/json" \
#        -d '{"tenure_months": 3, "monthly_charges": 89.0, ...}'
# =============================================================================

import json
import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime

try:
    from flask import Flask, request, jsonify
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Flask not installed. Run: pip install flask")

from config import BEST_MODEL_PATH, NUMERICAL_FEATURES, CATEGORICAL_FEATURES


app = Flask(__name__) if FLASK_AVAILABLE else None

# ─── Load model at startup (not on every request!) ────────────────────────────
MODEL = None
MODEL_LOADED_AT = None

def load_model():
    global MODEL, MODEL_LOADED_AT
    if os.path.exists(BEST_MODEL_PATH):
        MODEL = joblib.load(BEST_MODEL_PATH)
        MODEL_LOADED_AT = datetime.now().isoformat()
        print(f"✅ Model loaded: {type(MODEL.named_steps['classifier']).__name__}")
    else:
        print(f"❌ Model not found: {BEST_MODEL_PATH}")
        print("   Run 4_model_training.py first!")


# ─── Feature Engineering ──────────────────────────────────────────────────────
def apply_feature_engineering(df):
    df = df.copy()
    df["avg_monthly_charge"] = (df.get("total_charges", 0) / (df.get("tenure_months", 1) + 1)).round(2)
    df["engagement_score"]   = df.get("num_products", 1) - df.get("support_calls", 0) - df.get("late_payments", 0)
    df["risk_score"]         = df.get("support_calls", 0) * 2 + df.get("late_payments", 0) * 3
    df["is_long_term"]       = (df.get("tenure_months", 0) >= 24).astype(int)
    df["is_monthly_contract"]= (df.get("contract_type", "") == "Month-to-month").astype(int)
    df["high_charges"]       = (df.get("monthly_charges", 0) > 65).astype(int)
    return df


# ─── Input Validation ─────────────────────────────────────────────────────────
REQUIRED_FIELDS = {
    "age": (int, float),
    "tenure_months": (int, float),
    "monthly_charges": (int, float),
    "num_products": (int, float),
}

def validate_input(data):
    errors = []
    for field, types in REQUIRED_FIELDS.items():
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
        elif not isinstance(data[field], types):
            errors.append(f"Field '{field}' must be numeric")
    return errors


# ─── Endpoints ────────────────────────────────────────────────────────────────
if FLASK_AVAILABLE:

    @app.route("/health", methods=["GET"])
    def health():
        """
        Health check endpoint — used by load balancers, monitoring systems.
        Returns 200 OK if the service is running and model is loaded.
        """
        return jsonify({
            "status": "healthy",
            "model_loaded": MODEL is not None,
            "model_type": type(MODEL.named_steps["classifier"]).__name__ if MODEL else None,
            "loaded_at": MODEL_LOADED_AT,
            "timestamp": datetime.now().isoformat()
        }), 200


    @app.route("/model-info", methods=["GET"])
    def model_info():
        """Returns metadata about the loaded model."""
        if MODEL is None:
            return jsonify({"error": "Model not loaded"}), 503

        return jsonify({
            "model_type": type(MODEL.named_steps["classifier"]).__name__,
            "required_features": NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
            "target": "churn (1=will churn, 0=will stay)",
            "loaded_at": MODEL_LOADED_AT
        }), 200


    @app.route("/predict", methods=["POST"])
    def predict_single():
        """
        Predict churn for a single customer.

        Request body (JSON):
        {
            "age": 28,
            "tenure_months": 3,
            "monthly_charges": 89.0,
            "total_charges": 267.0,
            "num_products": 2,
            "support_calls": 6,
            "late_payments": 2,
            "gender": "Male",
            "contract_type": "Month-to-month",
            "payment_method": "Electronic check",
            "internet_service": "Fiber optic",
            "has_partner": "No",
            "has_dependents": "No"
        }

        Response:
        {
            "churn_probability": 0.87,
            "churn_prediction": 1,
            "risk_level": "HIGH RISK",
            "confidence": "87%",
            "action": "Immediate retention call + special offer"
        }
        """
        if MODEL is None:
            return jsonify({"error": "Model not loaded. Run 4_model_training.py first."}), 503

        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        # Validate input
        errors = validate_input(data)
        if errors:
            return jsonify({"errors": errors}), 422

        # Predict
        df = pd.DataFrame([data])
        df = apply_feature_engineering(df)

        proba = float(MODEL.predict_proba(df)[0][1])
        pred  = int(proba >= 0.5)

        if proba >= 0.75:   risk = "HIGH RISK";     action = "Immediate retention call + special offer"
        elif proba >= 0.50: risk = "MEDIUM RISK";   action = "Send retention email with discount"
        elif proba >= 0.25: risk = "LOW RISK";      action = "Monitor closely"
        else:               risk = "VERY LOW RISK"; action = "No action needed"

        return jsonify({
            "churn_probability": round(proba, 4),
            "churn_prediction": pred,
            "risk_level": risk,
            "confidence": f"{proba*100:.1f}%",
            "action_recommended": action
        }), 200


    @app.route("/predict-batch", methods=["POST"])
    def predict_batch():
        """
        Predict churn for multiple customers in one request.

        Request body:
        {
            "customers": [
                {"age": 28, "tenure_months": 3, ...},
                {"age": 45, "tenure_months": 54, ...}
            ],
            "threshold": 0.5
        }
        """
        if MODEL is None:
            return jsonify({"error": "Model not loaded"}), 503

        body = request.get_json()
        if not body or "customers" not in body:
            return jsonify({"error": "Request must have 'customers' list"}), 400

        customers  = body["customers"]
        threshold  = body.get("threshold", 0.5)

        if not customers:
            return jsonify({"error": "Empty customers list"}), 400

        df = pd.DataFrame(customers)
        df = apply_feature_engineering(df)

        probas = MODEL.predict_proba(df)[:, 1]
        preds  = (probas >= threshold).astype(int)

        results = []
        for i, (proba, pred) in enumerate(zip(probas, preds)):
            results.append({
                "index": i,
                "churn_probability": round(float(proba), 4),
                "churn_prediction": int(pred),
                "risk_level": (
                    "HIGH RISK" if proba >= 0.75 else
                    "MEDIUM RISK" if proba >= 0.50 else
                    "LOW RISK" if proba >= 0.25 else
                    "VERY LOW RISK"
                )
            })

        high_risk_count = sum(1 for r in results if r["churn_prediction"] == 1)

        return jsonify({
            "total_customers": len(customers),
            "threshold_used": threshold,
            "high_risk_count": high_risk_count,
            "churn_rate": round(high_risk_count / len(customers), 3),
            "predictions": results
        }), 200


    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found", "available": ["/health", "/model-info", "/predict", "/predict-batch"]}), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error", "message": str(e)}), 500


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not FLASK_AVAILABLE:
        print("Install Flask: pip install flask")
        exit(1)

    load_model()

    print("\n" + "🌐 " * 20)
    print("     FLASK API SERVER STARTING")
    print("🌐 " * 20)
    print(f"\n  URL:       http://localhost:5000")
    print(f"  Endpoints:")
    print(f"    GET  /health          — Health check")
    print(f"    GET  /model-info      — Model metadata")
    print(f"    POST /predict         — Single customer prediction")
    print(f"    POST /predict-batch   — Batch prediction")
    print(f"\n  Example:")
    print(f"""  curl -X POST http://localhost:5000/predict \\
       -H "Content-Type: application/json" \\
       -d '{{"age":28,"tenure_months":3,"monthly_charges":89,"total_charges":267,
            "num_products":2,"support_calls":6,"late_payments":2,
            "gender":"Male","contract_type":"Month-to-month",
            "payment_method":"Electronic check","internet_service":"Fiber optic",
            "has_partner":"No","has_dependents":"No"}}'""")

    app.run(debug=True, host="0.0.0.0", port=5000)
