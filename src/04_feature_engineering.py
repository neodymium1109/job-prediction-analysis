"""
Step 4: Feature Engineering
Encodes categorical variables, scales numerical features,
saves transformed data and encoder/scaler objects.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INPUT_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "features.csv")
TARGET_COL = "placement_status"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run 02_data_cleaning.py first.")
        sys.exit(1)

    print(f"Loading cleaned data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Shape: {df.shape}")

    if TARGET_COL not in df.columns:
        print(f"ERROR: Target column '{TARGET_COL}' not found in dataset.")
        sys.exit(1)

    target = df[TARGET_COL].copy()
    feature_df = df.drop(columns=[TARGET_COL])

    # Identify column types
    num_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = feature_df.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"\nNumerical columns to scale ({len(num_cols)}): {num_cols}")
    print(f"Categorical columns to encode ({len(cat_cols)}): {cat_cols}")

    # Encode categorical columns with LabelEncoder
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        feature_df[col] = le.fit_transform(feature_df[col].astype(str))
        encoders[col] = le
        print(f"  Label-encoded '{col}': {list(le.classes_)[:10]}{'...' if len(le.classes_) > 10 else ''}")

    # Save encoders
    if encoders:
        enc_path = os.path.join(MODELS_DIR, "label_encoders.pkl")
        joblib.dump(encoders, enc_path)
        print(f"\nLabel encoders saved to {enc_path}")

    # Scale numerical columns
    scaler = StandardScaler()
    if num_cols:
        feature_df[num_cols] = scaler.fit_transform(feature_df[num_cols])
        scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        print(f"StandardScaler fitted and saved to {scaler_path}")
    else:
        print("No numerical columns to scale.")

    # Save column order for inference
    col_order_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
    joblib.dump(list(feature_df.columns), col_order_path)
    print(f"Feature column order saved to {col_order_path}")

    # Recombine with target
    feature_df[TARGET_COL] = target.values

    # Save features
    feature_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nFeature-engineered data saved to {OUTPUT_PATH}")
    print(f"Final shape: {feature_df.shape}")
    print(f"\nSample:")
    print(feature_df.head())

    return feature_df


if __name__ == "__main__":
    main()
