"""
Step 5: Database Storage
Connects to MySQL, creates database and tables,
inserts cleaned data into candidates table.
"""

import os
import sys
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ENV_PATH = os.path.join(BASE_DIR, ".env")
INPUT_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")
TARGET_COL = "placement_status"


def get_mysql_connection(host, port, user, password, database=None):
    try:
        import mysql.connector
    except ImportError:
        print("mysql-connector-python not installed. Run: pip install mysql-connector-python")
        sys.exit(1)

    params = dict(host=host, port=int(port), user=user, password=password)
    if database:
        params["database"] = database
    try:
        conn = mysql.connector.connect(**params)
        return conn
    except mysql.connector.Error as e:
        print(f"MySQL connection error: {e}")
        print("Please check your .env credentials and ensure MySQL is running.")
        return None


def python_type_to_mysql(dtype):
    if pd.api.types.is_integer_dtype(dtype):
        return "INT"
    elif pd.api.types.is_float_dtype(dtype):
        return "FLOAT"
    else:
        return "VARCHAR(255)"


def create_candidates_table(cursor, df):
    cols_def = []
    for col in df.columns:
        mysql_type = python_type_to_mysql(df[col].dtype)
        safe_col = f"`{col}`"
        cols_def.append(f"  {safe_col} {mysql_type}")

    create_sql = (
        "CREATE TABLE IF NOT EXISTS candidates (\n"
        "  id INT AUTO_INCREMENT PRIMARY KEY,\n"
        + ",\n".join(cols_def)
        + "\n);"
    )
    cursor.execute(create_sql)
    print("  Table 'candidates' ready.")


def create_predictions_table(cursor):
    sql = """
    CREATE TABLE IF NOT EXISTS predictions (
      id INT AUTO_INCREMENT PRIMARY KEY,
      candidate_id INT,
      model_name VARCHAR(100),
      prediction INT,
      probability FLOAT,
      predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      FOREIGN KEY (candidate_id) REFERENCES candidates(id)
    );
    """
    cursor.execute(sql)
    print("  Table 'predictions' ready.")


def insert_candidates(conn, cursor, df, batch_size=1000):
    cols = [f"`{c}`" for c in df.columns]
    placeholders = ", ".join(["%s"] * len(df.columns))
    insert_sql = f"INSERT INTO candidates ({', '.join(cols)}) VALUES ({placeholders})"

    records = [tuple(row) for row in df.itertuples(index=False, name=None)]
    total = len(records)
    inserted = 0

    for i in range(0, total, batch_size):
        batch = records[i: i + batch_size]
        cursor.executemany(insert_sql, batch)
        conn.commit()
        inserted += len(batch)
        print(f"  Inserted {inserted}/{total} rows...", end="\r")

    print(f"\n  Done. Total inserted: {inserted}")
    return inserted


def main():
    load_dotenv(ENV_PATH)

    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db_name = os.getenv("DB_NAME", "job_acceptance_db")
    user = os.getenv("DB_USER", "")
    password = os.getenv("DB_PASSWORD", "")

    if not user or user == "your_username":
        print("WARNING: DB_USER is not set in .env. Please configure your credentials.")
        print("Skipping database step.")
        return

    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run 02_data_cleaning.py first.")
        sys.exit(1)

    print(f"Loading cleaned data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Shape: {df.shape}")

    # Connect without database first to create it
    print(f"\nConnecting to MySQL at {host}:{port}...")
    conn = get_mysql_connection(host, port, user, password)
    if conn is None:
        return

    cursor = conn.cursor()

    # Create database if not exists
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`;")
    cursor.execute(f"USE `{db_name}`;")
    print(f"Database '{db_name}' selected.")

    # Create tables
    print("\nCreating tables...")
    create_candidates_table(cursor, df)
    create_predictions_table(cursor)

    # Check if data already exists
    cursor.execute("SELECT COUNT(*) FROM candidates;")
    existing = cursor.fetchone()[0]
    if existing > 0:
        print(f"\n  candidates table already has {existing:,} rows. Skipping insert.")
    else:
        print(f"\nInserting {len(df):,} records into candidates table...")
        insert_candidates(conn, cursor, df)

    # Row counts
    cursor.execute("SELECT COUNT(*) FROM candidates;")
    cand_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM predictions;")
    pred_count = cursor.fetchone()[0]

    print(f"\nRow counts:")
    print(f"  candidates: {cand_count:,}")
    print(f"  predictions: {pred_count:,}")

    cursor.close()
    conn.close()
    print("\nDatabase connection closed.")


if __name__ == "__main__":
    main()
