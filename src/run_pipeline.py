"""
Pipeline Runner
Executes all steps in sequence: data collection → cleaning → EDA →
feature engineering → database storage → ML modeling.
"""

import sys
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))


def run_step(step_num, name, module_name):
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        import importlib
        mod = importlib.import_module(module_name)
        mod.main()
        elapsed = time.time() - t0
        print(f"\n[OK] Step {step_num} completed in {elapsed:.1f}s")
        return True
    except SystemExit as e:
        print(f"\n[SKIP] Step {step_num} exited with code {e.code}")
        return False
    except Exception as e:
        print(f"\n[ERROR] Step {step_num} failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("Job Acceptance Prediction System — Full Pipeline")
    print(f"Working directory: {BASE_DIR}")

    steps = [
        (1, "Data Collection",       "01_data_collection"),
        (2, "Data Cleaning",         "02_data_cleaning"),
        (3, "EDA",                   "03_eda"),
        (4, "Feature Engineering",   "04_feature_engineering"),
        (5, "Database Storage",      "05_database_storage"),
        (6, "ML Modeling",           "06_ml_modeling"),
    ]

    results = {}
    for step_num, name, module in steps:
        ok = run_step(step_num, name, module)
        results[name] = ok
        if not ok and step_num in (1, 2, 4):
            print(f"\nCritical step failed. Cannot continue. Exiting.")
            break

    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    for name, ok in results.items():
        status = "OK" if ok else "FAILED/SKIPPED"
        print(f"  {name:<30} {status}")

    print(f"\nTo launch the dashboard:")
    print(f"  streamlit run src/07_streamlit_dashboard.py")


if __name__ == "__main__":
    main()
