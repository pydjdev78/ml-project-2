# =============================================================================
# 2_eda.py — Exploratory Data Analysis (EDA)
# =============================================================================
#
# CONCEPT: EDA is the most important step in any ML project. Before building
# any model, you MUST understand your data deeply:
#   • What does the data look like? (shape, dtypes, head)
#   • Are there missing values? Duplicates?
#   • What is the distribution of each feature?
#   • Are there outliers?
#   • How are features correlated with each other and with the target?
#   • Is the target class balanced or imbalanced?
#
# EDA guides ALL future decisions: which features to keep, how to handle
# missing values, which models to try, etc.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

from config import RAW_DATA_PATH, EDA_PLOTS_DIR, TARGET_COLUMN

# ─── Plot Styling ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi": 100, "font.size": 11})

CHURN_COLORS = {0: "#2ecc71", 1: "#e74c3c"}   # green = stayed, red = churned


def load_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"✅ Loaded data: {df.shape[0]} rows × {df.shape[1]} columns\n")
    return df


# ─── 1. Basic Info ─────────────────────────────────────────────────────────────
def basic_info(df):
    """
    CONCEPT: First look at the data — always do this before anything else.
    """
    print("=" * 60)
    print("  SECTION 1: BASIC DATA INFORMATION")
    print("=" * 60)

    print(f"\n📏 Shape: {df.shape}")
    print(f"\n📋 Column Data Types:\n{df.dtypes}")
    print(f"\n🔍 First 5 rows:\n{df.head()}")
    print(f"\n📊 Statistical Summary (Numerical):\n{df.describe().round(2)}")
    print(f"\n📊 Statistical Summary (Categorical):\n{df.describe(include='object')}")

    # Missing values
    missing = df.isnull().sum()
    missing_pct = (df.isnull().mean() * 100).round(2)
    missing_df = pd.DataFrame({
        "Missing Count": missing,
        "Missing %": missing_pct
    }).query("`Missing Count` > 0")

    print(f"\n⚠️  Missing Values:\n{missing_df}")
    print(f"\n🔁 Duplicate Rows: {df.duplicated().sum()}")


# ─── 2. Target Distribution ────────────────────────────────────────────────────
def target_distribution(df):
    """
    CONCEPT: Class Distribution / Class Imbalance
    If the target is heavily skewed (e.g., 95% No, 5% Yes), simple accuracy
    is misleading. A model that always predicts "No" would be 95% accurate
    but completely useless. Always check this FIRST.
    """
    print("\n" + "=" * 60)
    print("  SECTION 2: TARGET VARIABLE DISTRIBUTION")
    print("=" * 60)

    counts = df[TARGET_COLUMN].value_counts()
    pcts   = df[TARGET_COLUMN].value_counts(normalize=True) * 100
    print(f"\nClass Counts:\n{counts}")
    print(f"\nClass Percentages:\n{pcts.round(2)}")
    print(f"\n⚠️  Imbalance Ratio (Majority/Minority): {counts[0]/counts[1]:.2f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Target Variable: Customer Churn Distribution", fontsize=14, fontweight="bold")

    # Bar chart
    ax = axes[0]
    bars = ax.bar(["No Churn (0)", "Churn (1)"], counts.values,
                  color=[CHURN_COLORS[0], CHURN_COLORS[1]], edgecolor="black", linewidth=0.8)
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f"{pct:.1f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_title("Class Count")

    # Pie chart
    axes[1].pie(counts.values, labels=["No Churn", "Churn"],
                colors=[CHURN_COLORS[0], CHURN_COLORS[1]],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "black", "linewidth": 0.8})
    axes[1].set_title("Class Proportion")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "01_target_distribution.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 01_target_distribution.png")


# ─── 3. Numerical Feature Distributions ───────────────────────────────────────
def numerical_distributions(df):
    """
    CONCEPT: Understanding numerical feature distributions helps you:
    1. Identify outliers (values far from the bulk of data)
    2. Decide if scaling is needed (distributions with very different ranges)
    3. Spot skewed features that may need log transformation
    4. See how each feature differs between churned and non-churned customers
    """
    print("\n" + "=" * 60)
    print("  SECTION 3: NUMERICAL FEATURE DISTRIBUTIONS")
    print("=" * 60)

    num_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
                "num_products", "support_calls", "late_payments"]

    fig, axes = plt.subplots(len(num_cols), 2, figsize=(16, 5 * len(num_cols)))
    fig.suptitle("Numerical Features: Distribution & Churn Comparison", fontsize=14, fontweight="bold")

    for i, col in enumerate(num_cols):
        col_data = df[col].dropna()

        # Left: Histogram with KDE
        axes[i, 0].hist(col_data, bins=40, color="#3498db", alpha=0.7, edgecolor="black", linewidth=0.5)
        axes[i, 0].set_title(f"{col} — Overall Distribution")
        axes[i, 0].set_xlabel(col)
        axes[i, 0].set_ylabel("Frequency")

        # Add summary stats as text
        axes[i, 0].axvline(col_data.mean(), color="red", linestyle="--", label=f"Mean: {col_data.mean():.1f}")
        axes[i, 0].axvline(col_data.median(), color="orange", linestyle="--", label=f"Median: {col_data.median():.1f}")
        axes[i, 0].legend(fontsize=9)

        # Right: Box plot split by churn (KEY INSIGHT CHART)
        churn_0 = df[df[TARGET_COLUMN] == 0][col].dropna()
        churn_1 = df[df[TARGET_COLUMN] == 1][col].dropna()
        axes[i, 1].boxplot([churn_0, churn_1],
                           labels=["No Churn", "Churn"],
                           patch_artist=True,
                           boxprops={"facecolor": "#ecf0f1"},
                           medianprops={"color": "red", "linewidth": 2})
        axes[i, 1].set_title(f"{col} — By Churn Status")
        axes[i, 1].set_ylabel(col)

        # Print statistics
        print(f"\n{col}:")
        print(f"  No Churn  → mean={churn_0.mean():.2f}, median={churn_0.median():.2f}")
        print(f"  Churned   → mean={churn_1.mean():.2f}, median={churn_1.median():.2f}")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "02_numerical_distributions.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 02_numerical_distributions.png")


# ─── 4. Categorical Features Analysis ─────────────────────────────────────────
def categorical_analysis(df):
    """
    CONCEPT: For categorical features, analyze churn rate within each category.
    This reveals which categories are high-risk (e.g., month-to-month contracts
    have much higher churn than 2-year contracts).
    """
    print("\n" + "=" * 60)
    print("  SECTION 4: CATEGORICAL FEATURE ANALYSIS")
    print("=" * 60)

    cat_cols = ["gender", "contract_type", "payment_method",
                "internet_service", "has_partner", "has_dependents"]

    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    axes = axes.flatten()
    fig.suptitle("Categorical Features: Churn Rate by Category", fontsize=14, fontweight="bold")

    for i, col in enumerate(cat_cols):
        churn_rate = df.groupby(col)[TARGET_COLUMN].mean().sort_values(ascending=False)
        counts = df[col].value_counts()

        ax = axes[i]
        bars = ax.bar(churn_rate.index, churn_rate.values * 100,
                      color=sns.color_palette("Set2", len(churn_rate)),
                      edgecolor="black", linewidth=0.8)

        for bar, (cat, rate) in zip(bars, churn_rate.items()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{rate*100:.1f}%\n(n={counts[cat]})",
                    ha="center", va="bottom", fontsize=9)

        ax.set_title(f"Churn Rate by {col}")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel(col)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, churn_rate.max() * 120)

        print(f"\n{col} — Churn Rate per Category:")
        for cat, rate in churn_rate.items():
            print(f"  {cat:25s}: {rate:.1%}")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "03_categorical_analysis.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 03_categorical_analysis.png")


# ─── 5. Correlation Heatmap ────────────────────────────────────────────────────
def correlation_heatmap(df):
    """
    CONCEPT: Correlation Matrix
    Shows how strongly pairs of numerical variables are linearly related.
    Range: -1 (perfect negative) to +1 (perfect positive), 0 = no correlation.

    Why it matters:
    1. High correlation with TARGET → good predictive feature
    2. High correlation BETWEEN features → multicollinearity (can hurt some models)
       → Solution: drop one of the correlated features
    """
    print("\n" + "=" * 60)
    print("  SECTION 5: CORRELATION ANALYSIS")
    print("=" * 60)

    num_df = df.select_dtypes(include="number").drop(columns=["customer_id"], errors="ignore")
    corr = num_df.corr()

    print(f"\nCorrelation with '{TARGET_COLUMN}':")
    print(corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False).round(3))

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))  # show lower triangle only
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "04_correlation_heatmap.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 04_correlation_heatmap.png")


# ─── 6. Outlier Detection ──────────────────────────────────────────────────────
def outlier_detection(df):
    """
    CONCEPT: Outlier Detection using IQR (Interquartile Range) Method
    IQR = Q3 - Q1
    Any value < Q1 - 1.5*IQR or > Q3 + 1.5*IQR is flagged as an outlier.

    Outliers can:
    - Skew model training (especially linear models and distance-based models)
    - Indicate data quality issues (wrong data entry)
    - Be genuine extreme events (keep them if real)
    """
    print("\n" + "=" * 60)
    print("  SECTION 6: OUTLIER DETECTION (IQR Method)")
    print("=" * 60)

    num_cols = ["age", "monthly_charges", "total_charges", "support_calls", "late_payments"]
    fig, axes = plt.subplots(1, len(num_cols), figsize=(20, 5))
    fig.suptitle("Outlier Detection — Box Plots (whiskers = IQR × 1.5)", fontsize=13, fontweight="bold")

    for i, col in enumerate(num_cols):
        data = df[col].dropna()
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_outliers = ((data < lower) | (data > upper)).sum()

        axes[i].boxplot(data, patch_artist=True, boxprops={"facecolor": "#3498db", "alpha": 0.6})
        axes[i].set_title(f"{col}\n({n_outliers} outliers)", fontsize=10)
        axes[i].set_xlabel(col)

        print(f"\n{col}:")
        print(f"  Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
        print(f"  Valid range: [{lower:.2f}, {upper:.2f}]")
        print(f"  Outliers detected: {n_outliers} ({n_outliers/len(data):.1%})")

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "05_outlier_detection.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 05_outlier_detection.png")


# ─── 7. Feature vs Target Scatter Plot ────────────────────────────────────────
def scatter_analysis(df):
    """
    CONCEPT: Visualizing feature relationships with scatter plots.
    Colored by churn status to see how features separate the classes.
    Good separation → feature is predictive!
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Feature Space — Churn Separation", fontsize=14, fontweight="bold")

    for ax, (x_col, y_col) in zip(axes, [
        ("tenure_months", "monthly_charges"),
        ("support_calls", "late_payments")
    ]):
        for churn_val, color, label in [(0, CHURN_COLORS[0], "No Churn"), (1, CHURN_COLORS[1], "Churned")]:
            mask = df[TARGET_COLUMN] == churn_val
            ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                       c=color, label=label, alpha=0.4, s=15)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{x_col} vs {y_col}")
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(EDA_PLOTS_DIR, "06_scatter_analysis.png"), bbox_inches="tight")
    plt.close()
    print(f"\n💾 Plot saved: 06_scatter_analysis.png")


# ─── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "🔍 " * 20)
    print("     EXPLORATORY DATA ANALYSIS (EDA)")
    print("🔍 " * 20 + "\n")

    df = load_data()
    basic_info(df)
    target_distribution(df)
    numerical_distributions(df)
    categorical_analysis(df)
    correlation_heatmap(df)
    outlier_detection(df)
    scatter_analysis(df)

    print("\n" + "✅ " * 20)
    print("     EDA COMPLETE — Check outputs/eda_plots/ for all visualizations")
    print("✅ " * 20)
