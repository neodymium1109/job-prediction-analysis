"""
Step 1: Data Collection
Downloads dataset from Google Drive and saves to data/placement_data.csv
"""

import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FILE_ID = "1h7IY0sNyW7tDoI03nO4lohiYk04o0Hqd"
OUTPUT_PATH = os.path.join(DATA_DIR, "placement_data.csv")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    try:
        import gdown
    except ImportError:
        print("gdown not installed. Run: pip install gdown")
        sys.exit(1)

    try:
        import pandas as pd
    except ImportError:
        print("pandas not installed. Run: pip install pandas")
        sys.exit(1)

    print("Downloading dataset from Google Drive...")
    url = f"https://drive.google.com/uc?id={FILE_ID}"

    try:
        gdown.download(url, OUTPUT_PATH, quiet=False)
    except Exception as e:
        print(f"Error downloading file: {e}")
        sys.exit(1)

    if not os.path.exists(OUTPUT_PATH):
        print(f"Download failed: file not found at {OUTPUT_PATH}")
        sys.exit(1)

    df = pd.read_csv(OUTPUT_PATH)
    print(f"\nDataset downloaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nNull counts:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    main()
