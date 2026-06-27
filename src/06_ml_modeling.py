"""
Step 6: ML Modeling
Trains Logistic Regression, Random Forest, and XGBoost models.
Evaluates, compares, saves best model and metrics.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
INPUT_PATH = os.path.join(DATA_DIR, "features.csv")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
METRICS_PATH = os.path.join(REPORTS_DIR, "model_metrics.csv")
TARGET_COL = "placement_status"


def evaluate_model(model, X_test, y_test, model_name):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    )
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run 04_feature_engineering.py first.")
        sys.exit(1)

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    try:
        from xgboost import XGBClassifier
        xgb_available = True
    except Exception:
        print("WARNING: xgboost unavailable (missing libomp?). Skipping XGBClassifier.")
        xgb_available = False

    print(f"Loading feature data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Shape: {df.shape}")

    if TARGET_COL not in df.columns:
        print(f"ERROR: Target column '{TARGET_COL}' not found.")
        sys.exit(1)

    X = df.drop(columns=[TARGET_COL]).values
    y = df[TARGET_COL].values

    print(f"\nClass distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }
    if xgb_available:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, random_state=42, eval_metric="logloss",
            use_label_encoder=False, n_jobs=-1, verbosity=0
        )

    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
        trained_models[name] = model
        print(f"  Accuracy={metrics['Accuracy']} | F1={metrics['F1 Score']} | ROC-AUC={metrics['ROC-AUC']}")

    metrics_df = pd.DataFrame(results)
    metrics_df = metrics_df.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)

    print("\n--- MODEL COMPARISON ---")
    print(metrics_df.to_string(index=False))

    # Save metrics
    metrics_df.to_csv(METRICS_PATH, index=False)
    print(f"\nMetrics saved to {METRICS_PATH}")

    # Save best model
    best_name = metrics_df.iloc[0]["Model"]
    best_model = trained_models[best_name]
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"Best model: '{best_name}' (ROC-AUC={metrics_df.iloc[0]['ROC-AUC']})")
    print(f"Best model saved to {BEST_MODEL_PATH}")

    return metrics_df


if __name__ == "__main__":
    main()
