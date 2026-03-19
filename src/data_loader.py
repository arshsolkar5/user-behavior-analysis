import pandas as pd
import os

RAW_PATH = "data/raw/user_behavior.csv"
PROCESSED_PATH = "data/processed/user_behavior_clean.csv"


def load_raw_data():
    print("Loading raw data...")
    df = pd.read_csv(RAW_PATH, parse_dates=['timestamp'])
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def inspect_data(df):
    print("\n--- Basic Info ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "No missing values found.")

    print("\n--- Duplicates ---")
    dupes = df.duplicated().sum()
    print(f"Duplicate rows: {dupes}")

    print("\n--- Basic Stats ---")
    print(df[['session_duration_mins', 'pages_visited']].describe().round(2))


def clean_data(df):
    print("\nCleaning data...")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows.")

    # Drop rows with missing critical fields
    critical_cols = ['user_id', 'session_id', 'timestamp', 'feature_used']
    before = len(df)
    df = df.dropna(subset=critical_cols)
    print(f"Dropped {before - len(df)} rows with missing critical values.")

    # Fix types
    df['is_premium'] = df['is_premium'].astype(bool)
    df['age_group'] = df['age_group'].astype('category')
    df['device_type'] = df['device_type'].astype('category')
    df['feature_used'] = df['feature_used'].astype('category')
    df['location'] = df['location'].astype('category')

    # Remove outliers in session_duration_mins (cap at 99th percentile)
    cap = df['session_duration_mins'].quantile(0.99)
    before = len(df)
    df = df[df['session_duration_mins'] <= cap]
    print(f"Dropped {before - len(df)} outlier rows (session duration > {cap:.1f} mins).")

    # Add derived time columns
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_name()
    df['month'] = df['timestamp'].dt.month_name()

    print(f"\nFinal clean shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def save_clean_data(df):
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"\nClean data saved to {PROCESSED_PATH}")


def run_pipeline():
    df = load_raw_data()
    inspect_data(df)
    df = clean_data(df)
    save_clean_data(df)
    return df


if __name__ == "__main__":
    run_pipeline()