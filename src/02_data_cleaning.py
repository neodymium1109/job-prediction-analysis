"""
Step 2: Data Cleaning
Loads raw data, handles missing values, removes duplicates,
fixes data types, encodes target column, saves cleaned data.
"""

import os
import sys
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_PATH = os.path.join(DATA_DIR, "placement_data.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")

TARGET_KEYWORDS = ["status", "placement", "accepted", "offer", "hired", "selected", "decision"]


def detect_target_column(df):
    """Detect target column by searching for likely names."""
    cols_lower = {col: col.lower() for col in df.columns}
    for col, col_l in cols_lower.items():
        for kw in TARGET_KEYWORDS:
            if kw in col_l:
                return col
    # fallback: last column if binary
    last_col = df.columns[-1]
    if df[last_col].nunique() <= 2:
        print(f"  Warning: Could not detect target by name. Using last column: '{last_col}'")
        return last_col
    return None


def encode_target(series):
    """Encode target column to binary 0/1."""
    unique_vals = series.dropna().unique()
    if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        return series.astype(int)

    # Try common string mappings
    pos_keywords = {"yes", "placed", "accepted", "hired", "1", "true", "selected", "offer accepted"}
    neg_keywords = {"no", "not placed", "rejected", "not hired", "0", "false", "not selected", "offer rejected"}

    val_map = {}
    for v in unique_vals:
        v_str = str(v).strip().lower()
        if v_str in pos_keywords:
            val_map[v] = 1
        elif v_str in neg_keywords:
            val_map[v] = 0
        else:
            val_map[v] = None

    if None in val_map.values():
        # sort and assign 0/1 based on order (alphabetical or numeric)
        sorted_vals = sorted(unique_vals, key=lambda x: str(x))
        val_map = {v: i for i, v in enumerate(sorted_vals)}
        print(f"  Auto-mapped target values: {val_map}")

    return series.map(val_map).astype(int)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run 01_data_collection.py first.")
        sys.exit(1)

    print(f"Loading data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Original shape: {df.shape}")

    # Detect target column
    target_col = detect_target_column(df)
    if target_col is None:
        print("ERROR: Could not detect target column.")
        sys.exit(1)
    print(f"Detected target column: '{target_col}'")

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"Removed {before - after} duplicate rows. Remaining: {after}")

    # Separate features and target
    target_series = df[target_col].copy()
    feature_cols = [c for c in df.columns if c != target_col]

    # Identify column types
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"\nNumerical columns ({len(num_cols)}): {num_cols}")
    print(f"Categorical columns ({len(cat_cols)}): {cat_cols}")

    # Impute numerical with median
    for col in num_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Imputed {missing} missing values in '{col}' with median={median_val:.4f}")

    # Impute categorical with mode
    for col in cat_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {missing} missing values in '{col}' with mode='{mode_val}'")

    # Encode target
    print(f"\nEncoding target column '{target_col}'...")
    df[target_col] = encode_target(target_series)
    print(f"  Target distribution:\n{df[target_col].value_counts()}")

    # Fix data types: strip whitespace from string columns
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip()

    # Rename target column to standard name if it's not already
    if target_col != "placement_status":
        df = df.rename(columns={target_col: "placement_status"})
        print(f"\nRenamed target column '{target_col}' -> 'placement_status'")

    # Final check
    print(f"\nCleaned data shape: {df.shape}")
    print(f"Missing values after cleaning: {df.isnull().sum().sum()}")

    print(f"\nSummary statistics:")
    print(df.describe(include="all"))

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nCleaned data saved to {OUTPUT_PATH}")

    return df


if __name__ == "__main__":
    main()
