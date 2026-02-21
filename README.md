# 🚀 Customer Churn Prediction — End-to-End ML Project

## 📌 Problem Statement
A telecom company wants to predict which customers will churn (leave) so they can proactively retain them.
This is a **Binary Classification** problem: Churn = 1 (Yes), No Churn = 0 (No).

---

## 📂 Project Structure
```
ml_churn_project/
│
├── README.md                    ← You are here
├── requirements.txt             ← All dependencies
├── config.py                    ← Centralized configuration
│
├── 1_data_generation.py         ← Step 1: Create synthetic dataset
├── 2_eda.py                     ← Step 2: Exploratory Data Analysis
├── 3_feature_engineering.py     ← Step 3: Preprocessing & Feature Engineering
├── 4_model_training.py          ← Step 4: Train multiple models + tuning
├── 5_evaluation.py              ← Step 5: Evaluate & compare models
├── 6_predict.py                 ← Step 6: Make predictions on new data
├── app.py                       ← Step 7: Flask REST API for deployment
│
├── data/
│   ├── raw_data.csv             ← Original dataset (generated)
│   └── processed_data.csv       ← Cleaned dataset
│
├── models/
│   ├── best_model.pkl           ← Saved best model
│   └── preprocessor.pkl         ← Saved preprocessing pipeline
│
└── outputs/
    ├── eda_plots/               ← EDA visualizations
    └── evaluation_plots/        ← Confusion matrix, ROC curve, etc.
```

---

## 🧠 ML Concepts Covered

| Concept | Where |
|---|---|
| Data Generation / Collection | `1_data_generation.py` |
| Exploratory Data Analysis (EDA) | `2_eda.py` |
| Missing Value Treatment | `3_feature_engineering.py` |
| Outlier Detection & Removal | `3_feature_engineering.py` |
| Feature Encoding (Label, OneHot) | `3_feature_engineering.py` |
| Feature Scaling (StandardScaler) | `3_feature_engineering.py` |
| Feature Engineering (new features) | `3_feature_engineering.py` |
| Train/Validation/Test Split | `4_model_training.py` |
| Handling Imbalanced Data | `4_model_training.py` |
| Multiple Algorithms | `4_model_training.py` |
| Cross-Validation (K-Fold) | `4_model_training.py` |
| Hyperparameter Tuning (GridSearchCV) | `4_model_training.py` |
| sklearn Pipelines | `4_model_training.py` |
| Evaluation Metrics | `5_evaluation.py` |
| Confusion Matrix | `5_evaluation.py` |
| ROC-AUC Curve | `5_evaluation.py` |
| Feature Importance | `5_evaluation.py` |
| Model Saving & Loading (joblib) | `4_model_training.py` + `6_predict.py` |
| Flask API Deployment | `app.py` |

---

## ▶️ How to Run (in order)

```bash
pip install -r requirements.txt

python 1_data_generation.py      # Creates data/raw_data.csv
python 2_eda.py                   # Saves plots to outputs/eda_plots/
python 3_feature_engineering.py  # Creates data/processed_data.csv
python 4_model_training.py       # Trains models, saves best_model.pkl
python 5_evaluation.py           # Full evaluation report + plots
python 6_predict.py              # Predict on new customers
python app.py                    # Start Flask API on http://localhost:5000
```

---

## 🏗️ ML Workflow (The Big Picture)

```
Raw Data → EDA → Preprocessing → Feature Engineering → Model Training
    → Cross Validation → Hyperparameter Tuning → Evaluation → Deployment
```

---

## 📊 Models Trained
1. **Logistic Regression** — Baseline linear model
2. **Decision Tree** — Interpretable tree-based model
3. **Random Forest** — Ensemble of Decision Trees (bagging)
4. **Gradient Boosting** — Sequential ensemble (boosting)
5. **Support Vector Machine (SVM)** — Kernel-based classifier

---

## 🔑 Key Interview Concepts

**Q: Why normalize/scale features?**
A: Algorithms like Logistic Regression and SVM are sensitive to feature magnitude. Scaling ensures no single feature dominates.

**Q: What is Cross-Validation?**
A: Instead of one train/test split, K-Fold CV splits data into K parts and trains K times. Gives a more reliable performance estimate.

**Q: How do you handle class imbalance?**
A: Use `class_weight='balanced'` in classifiers, or oversample minority class (SMOTE), or undersample majority class.

**Q: What is overfitting?**
A: Model performs well on training data but poorly on unseen test data. Fixed by regularization, pruning, dropout, or more data.

**Q: What metrics to use for imbalanced classification?**
A: Avoid accuracy. Use Precision, Recall, F1-Score, and ROC-AUC which are more informative for imbalanced classes.
