# =============================================================================
# 5_evaluation.py — Comprehensive Model Evaluation
# =============================================================================
#
# CONCEPTS COVERED:
#   1. Confusion Matrix
#   2. Classification Report (Precision, Recall, F1)
#   3. ROC Curve & AUC
#   4. Precision-Recall Curve
#   5. Probability Calibration
#   6. Feature Importance
#   7. Decision Threshold Tuning
#   8. Learning Curves (overfitting diagnosis)
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve,
    roc_auc_score, average_precision_score,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.inspection import permutation_importance

from config import (
    PROCESSED_DATA_PATH, BEST_MODEL_PATH, EVAL_PLOTS_DIR,
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE
)

ALL_NUMERICAL = NUMERICAL_FEATURES + [
    "avg_monthly_charge", "engagement_score", "risk_score",
    "is_long_term", "is_monthly_contract", "high_charges"
]

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 100})


# ─── Load Data and Model ───────────────────────────────────────────────────────
def load_all():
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

    model = joblib.load(BEST_MODEL_PATH)
    print(f"✅ Model loaded: {BEST_MODEL_PATH}")
    return model, X_train, X_val, X_test, y_train, y_val, y_test


# ─── 1. Confusion Matrix ───────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """
    CONCEPT: Confusion Matrix
    A 2×2 table showing prediction outcomes for binary classification:

          Predicted:  No    Yes
    Actual: No   [TN   FP]
            Yes  [FN   TP]

    - True Negative  (TN): Correctly predicted "no churn"
    - False Positive (FP): Incorrectly predicted "churn" for loyal customer (Type I Error)
    - False Negative (FN): Missed a churner — predicted "no churn" (Type II Error)
    - True Positive  (TP): Correctly predicted "churn"

    In churn prediction, FN is costly (missed a churner → lost revenue).
    FP is less bad (wasted a retention offer on loyal customer).
    → This means we care more about RECALL than PRECISION!

    CONCEPT: Derived Metrics
    - Accuracy  = (TP + TN) / total          ← misleading for imbalanced data
    - Precision = TP / (TP + FP)             ← of all predicted churn, % correct
    - Recall    = TP / (TP + FN)             ← of all actual churn, % caught
    - F1-Score  = 2 × (Precision × Recall) / (Precision + Recall)  ← harmonic mean
    - Specificity = TN / (TN + FP)           ← how well we catch non-churners
    """
    cm = confusion_matrix(y_true, y_pred)
    TN, FP, FN, TP = cm.ravel()

    print("\n" + "=" * 60)
    print("  CONFUSION MATRIX")
    print("=" * 60)
    print(f"\n  True Negatives  (TN): {TN:,}  — Correctly predicted No Churn")
    print(f"  False Positives (FP): {FP:,}  — Predicted Churn, Actually No Churn")
    print(f"  False Negatives (FN): {FN:,}  — Predicted No Churn, Actually Churned")
    print(f"  True Positives  (TP): {TP:,}  — Correctly predicted Churn")

    n = len(y_true)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (TP + TN) / n
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

    print(f"\n  Accuracy:    {accuracy:.4f}   ({accuracy*100:.1f}%)")
    print(f"  Precision:   {precision:.4f}   Of predicted churners, {precision*100:.1f}% are real")
    print(f"  Recall:      {recall:.4f}   Of actual churners, {recall*100:.1f}% were caught")
    print(f"  F1-Score:    {f1:.4f}   Balanced precision-recall score")
    print(f"  Specificity: {specificity:.4f}   Of non-churners, {specificity*100:.1f}% correctly identified")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Raw counts
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title("Raw Counts")

    # Normalized (shows percentages)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_norm.round(3),
                                    display_labels=["No Churn", "Churn"])
    disp2.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title("Normalized (Row %)")

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "01_confusion_matrix.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 01_confusion_matrix.png")

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


# ─── 2. Classification Report ──────────────────────────────────────────────────
def print_classification_report(y_true, y_pred):
    """
    CONCEPT: Classification Report
    Shows precision, recall, F1 for EACH class, plus macro and weighted averages.
    - Macro avg:    simple average across classes (treats classes equally)
    - Weighted avg: average weighted by class support (favors larger class)
    """
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))


# ─── 3. ROC Curve ─────────────────────────────────────────────────────────────
def plot_roc_curve(y_true, y_proba):
    """
    CONCEPT: ROC Curve (Receiver Operating Characteristic)
    Plots TPR (Recall) vs FPR (1 - Specificity) at every possible threshold.

    - TPR = TP / (TP + FN)  — how many churners we catch
    - FPR = FP / (FP + TN)  — how many non-churners we falsely flag

    Perfect model: curves to top-left corner (AUC = 1.0)
    Random model:  diagonal line (AUC = 0.5)
    AUC = 0.9 means: given a random churner and non-churner,
          the model ranks the churner higher 90% of the time.

    CONCEPT: Precision-Recall Curve
    Better than ROC for heavily imbalanced datasets.
    Plots precision vs recall at every threshold.
    AUC-PR (Average Precision) is the key metric here.
    """
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    precision_vals, recall_vals, thresholds_pr = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)

    print("\n" + "=" * 60)
    print("  ROC & PRECISION-RECALL CURVES")
    print("=" * 60)
    print(f"\n  ROC-AUC:          {roc_auc:.4f}")
    print(f"  Average Precision: {avg_precision:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Performance Curves", fontsize=14, fontweight="bold")

    # ROC Curve
    axes[0].plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    axes[0].fill_between(fpr, tpr, alpha=0.1, color="#e74c3c")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR / Recall)")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1.02])

    # Precision-Recall Curve
    axes[1].plot(recall_vals, precision_vals, color="#3498db", lw=2,
                 label=f"PR Curve (AP = {avg_precision:.3f})")
    baseline = y_true.mean()
    axes[1].axhline(y=baseline, color="gray", linestyle="--", label=f"Baseline ({baseline:.2f})")
    axes[1].fill_between(recall_vals, precision_vals, alpha=0.1, color="#3498db")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="upper right")
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "02_roc_pr_curves.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 02_roc_pr_curves.png")

    return roc_auc, avg_precision


# ─── 4. Decision Threshold Tuning ─────────────────────────────────────────────
def threshold_analysis(y_true, y_proba):
    """
    CONCEPT: Classification Threshold
    By default, classifiers use threshold=0.5: if P(churn) >= 0.5 → predict churn.
    But this default is arbitrary! You can tune it:

    - LOWER threshold (e.g., 0.3): More people classified as churn
      → Higher Recall (catch more churners) but lower Precision (more false alarms)
      → Better when missing a churner is costly (churn cost > retention offer cost)

    - HIGHER threshold (e.g., 0.7): Fewer people classified as churn
      → Higher Precision but lower Recall
      → Better when false alarms are costly (e.g., expensive retention campaigns)

    The F1-maximizing threshold is usually a good default.
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    precisions, recalls, f1s, accuracies = [], [], [], []

    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        p = np.sum((y_pred_t == 1) & (y_true == 1)) / max(np.sum(y_pred_t == 1), 1)
        r = np.sum((y_pred_t == 1) & (y_true == 1)) / max(np.sum(y_true == 1), 1)
        f = 2 * p * r / max(p + r, 1e-9)
        a = np.mean(y_pred_t == y_true)
        precisions.append(p); recalls.append(r); f1s.append(f); accuracies.append(a)

    best_thresh_idx = np.argmax(f1s)
    best_thresh = thresholds[best_thresh_idx]

    print("\n" + "=" * 60)
    print("  THRESHOLD ANALYSIS")
    print("=" * 60)
    print(f"  Default threshold (0.5):")
    idx_05 = np.argmin(np.abs(thresholds - 0.5))
    print(f"    Precision={precisions[idx_05]:.3f}, Recall={recalls[idx_05]:.3f}, F1={f1s[idx_05]:.3f}")
    print(f"\n  Best F1 threshold ({best_thresh:.2f}):")
    print(f"    Precision={precisions[best_thresh_idx]:.3f}, Recall={recalls[best_thresh_idx]:.3f}, F1={f1s[best_thresh_idx]:.3f}")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(thresholds, precisions, label="Precision", color="#e74c3c", lw=2)
    ax.plot(thresholds, recalls,   label="Recall",    color="#3498db", lw=2)
    ax.plot(thresholds, f1s,       label="F1-Score",  color="#2ecc71", lw=2)
    ax.axvline(best_thresh, color="orange", linestyle="--",
               label=f"Best F1 threshold = {best_thresh:.2f}")
    ax.axvline(0.5, color="gray", linestyle=":", label="Default threshold = 0.50")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Metrics at Different Thresholds", fontweight="bold")
    ax.legend()
    ax.set_xlim([0.1, 0.9])
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "03_threshold_analysis.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 03_threshold_analysis.png")

    return best_thresh


# ─── 5. Feature Importance ────────────────────────────────────────────────────
def plot_feature_importance(model, X_test, y_test):
    """
    CONCEPT: Feature Importance
    Which features does the model rely on most? Two approaches:

    1. Model-native importance (for tree-based models):
       - Based on how often and how much each feature reduces impurity
       - Fast but biased toward high-cardinality features

    2. Permutation Importance:
       - Randomly shuffle one feature at a time, measure how much performance drops
       - Model-agnostic, more reliable
       - Expensive (many model evaluations needed)

    Business value: Shows which customer signals are most predictive of churn.
    """
    print("\n" + "=" * 60)
    print("  FEATURE IMPORTANCE")
    print("=" * 60)

    # Permutation importance (works for any model)
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="roc_auc"
    )

    # Get feature names from pipeline
    preprocessor = model.named_steps["preprocessor"]
    num_features = ALL_NUMERICAL

    try:
        ohe = preprocessor.named_transformers_["cat"]["encoder"]
        cat_features = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    except Exception:
        cat_features = []

    feature_names = num_features + cat_features

    importance_df = pd.DataFrame({
        "feature":    feature_names[:len(result.importances_mean)],
        "importance": result.importances_mean[:len(feature_names)],
        "std":        result.importances_std[:len(feature_names)]
    }).sort_values("importance", ascending=False)

    print(f"\n  Top 15 Most Important Features (by Permutation Importance):")
    print(importance_df.head(15).to_string(index=False))

    # Plot top 20
    top_n = importance_df.head(20)
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["#e74c3c" if v > 0 else "#95a5a6" for v in top_n["importance"]]
    bars = ax.barh(top_n["feature"][::-1], top_n["importance"][::-1], color=colors[::-1],
                   xerr=top_n["std"][::-1], capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Permutation Importance (AUC decrease when feature shuffled)")
    ax.set_title("Feature Importance (Permutation Method)", fontweight="bold")
    ax.set_xlim(left=max(-0.02, top_n["importance"].min() - 0.01))

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "04_feature_importance.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 04_feature_importance.png")


# ─── 6. Learning Curves (Overfitting Diagnosis) ───────────────────────────────
def plot_learning_curves(model, X_train, y_train):
    """
    CONCEPT: Learning Curves — Diagnosing Bias vs Variance
    Plot train score and validation score vs training set size.

    Interpreting the curves:
    ┌──────────────────────────────────────────────────────────────┐
    │ HIGH BIAS (Underfitting):  Both train and val scores are LOW  │
    │   → Model too simple; add more features or use complex model  │
    │                                                                │
    │ HIGH VARIANCE (Overfitting): Train score HIGH, val score LOW  │
    │   → Model memorizing training data; add regularization,       │
    │     reduce features, or get more training data                │
    │                                                                │
    │ GOOD FIT: Both scores converge to a high value                │
    └──────────────────────────────────────────────────────────────┘
    """
    print("\n🔄 Computing learning curves (may take a moment)...")

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 8),
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    gap = train_mean[-1] - val_mean[-1]
    if gap > 0.05:
        diagnosis = f"⚠️  OVERFITTING gap={gap:.3f} (add regularization or more data)"
    elif val_mean[-1] < 0.70:
        diagnosis = f"⚠️  UNDERFITTING (try more complex model or more features)"
    else:
        diagnosis = f"✅  GOOD FIT (train-val gap={gap:.3f})"

    print(f"\n  Final Train AUC: {train_mean[-1]:.4f} ± {train_std[-1]:.4f}")
    print(f"  Final Val AUC:   {val_mean[-1]:.4f} ± {val_std[-1]:.4f}")
    print(f"  Diagnosis:       {diagnosis}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_mean, "o-", color="#e74c3c", label="Training Score")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#e74c3c")
    ax.plot(train_sizes, val_mean, "o-", color="#3498db", label="Validation Score")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="#3498db")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("ROC-AUC Score")
    ax.set_title(f"Learning Curves\n{diagnosis}", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_ylim([0.5, 1.05])
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "05_learning_curves.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 05_learning_curves.png")


# ─── 7. Score Distribution ────────────────────────────────────────────────────
def plot_score_distribution(y_true, y_proba):
    """
    Shows distribution of predicted probabilities for churners vs non-churners.
    A well-separated distribution → model discriminates well.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(y_proba[y_true == 0], bins=50, alpha=0.6, color="#2ecc71", label="No Churn (y=0)", density=True)
    ax.hist(y_proba[y_true == 1], bins=50, alpha=0.6, color="#e74c3c", label="Churned (y=1)",  density=True)
    ax.axvline(0.5, color="black", linestyle="--", label="Default threshold = 0.5")
    ax.set_xlabel("Predicted Churn Probability")
    ax.set_ylabel("Density")
    ax.set_title("Predicted Probability Distribution by Class", fontweight="bold")
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_PLOTS_DIR, "06_score_distribution.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Saved: 06_score_distribution.png")


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "📊 " * 20)
    print("     FULL MODEL EVALUATION ON TEST SET")
    print("📊 " * 20)
    print("\n⚠️  Using the HELD-OUT TEST SET for the first (and only) time!\n")

    model, X_train, X_val, X_test, y_train, y_val, y_test = load_all()

    # Get predictions
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Run all evaluations
    metrics = plot_confusion_matrix(y_test, y_pred, "Test Set — Confusion Matrix")
    print_classification_report(y_test, y_pred)
    roc_auc, avg_prec = plot_roc_curve(y_test, y_proba)
    best_thresh = threshold_analysis(y_test, y_proba)
    plot_feature_importance(model, X_test, y_test)
    plot_learning_curves(model, X_train, y_train)
    plot_score_distribution(y_test, y_proba)

    # Final Summary
    print("\n" + "=" * 65)
    print("  FINAL MODEL PERFORMANCE SUMMARY (Test Set)")
    print("=" * 65)
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  Precision:         {metrics['precision']:.4f}")
    print(f"  Recall:            {metrics['recall']:.4f}")
    print(f"  F1-Score:          {metrics['f1']:.4f}")
    print(f"  ROC-AUC:           {roc_auc:.4f}")
    print(f"  Average Precision: {avg_prec:.4f}")
    print(f"\n  Optimal Threshold: {best_thresh:.2f} (maximizes F1)")
    print(f"\n  All evaluation plots saved to: {EVAL_PLOTS_DIR}")
    print("\n✅ EVALUATION COMPLETE!")
