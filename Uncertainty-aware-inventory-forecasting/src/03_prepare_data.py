
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------
DATA_PATH = Path("data/raw/sales_data.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="raise")

required = ["Date", "Store ID", "Product ID", "Demand"]
missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df[required].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

df = df.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

# One observation per date and store-product pair
keys = ["Date", "Store ID", "Product ID"]

if df.duplicated(subset=keys).any():
    raise ValueError("Duplicate date-store-product keys found.")

# --------------------------------------------------
# 3. Chronological split by unique dates
# --------------------------------------------------
dates = np.array(sorted(df["Date"].unique()))
n_dates = len(dates)

train_end = int(n_dates * 0.70)
validation_end = int(n_dates * 0.85)

train_dates = dates[:train_end]
validation_dates = dates[train_end:validation_end]
test_dates = dates[validation_end:]

train_end_date = pd.Timestamp(train_dates[-1])
validation_start_date = pd.Timestamp(validation_dates[0])
validation_end_date = pd.Timestamp(validation_dates[-1])
test_start_date = pd.Timestamp(test_dates[0])
test_end_date = pd.Timestamp(test_dates[-1])

print("\n--- CHRONOLOGICAL SPLIT ---")
print(f"Total unique dates: {n_dates}")
print(
    f"Training: {train_dates[0]} to {train_end_date} "
    f"({len(train_dates)} dates)"
)
print(
    f"Validation: {validation_start_date} to {validation_end_date} "
    f"({len(validation_dates)} dates)"
)
print(
    f"Test: {test_start_date} to {test_end_date} "
    f"({len(test_dates)} dates)"
)

# --------------------------------------------------
# 4. Create a seasonal-naive baseline
# Predict demand using demand from 7 days earlier
# within the same store-product series.
# --------------------------------------------------
df["Demand_lag_7"] = (
    df.groupby(["Store ID", "Product ID"])["Demand"]
    .shift(7)
)

# --------------------------------------------------
# 5. Save chronological splits
# --------------------------------------------------
train = df[df["Date"].isin(train_dates)].copy()
validation = df[df["Date"].isin(validation_dates)].copy()
test = df[df["Date"].isin(test_dates)].copy()

train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\n--- SAVED DATASETS ---")
print(f"Training rows: {len(train):,}")
print(f"Validation rows: {len(validation):,}")
print(f"Test rows: {len(test):,}")

# --------------------------------------------------
# 6. Evaluate baseline on validation only
# Exclude rows without a 7-day historical value.
# --------------------------------------------------
val_eval = validation.dropna(subset=["Demand_lag_7"]).copy()

if val_eval.empty:
    raise ValueError("No valid validation baseline predictions.")

actual = val_eval["Demand"]
predicted = val_eval["Demand_lag_7"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
wape = (
    np.abs(actual - predicted).sum() / np.abs(actual).sum()
) * 100

print("\n--- 7-DAY SEASONAL-NAIVE VALIDATION BASELINE ---")
print(f"Evaluation rows: {len(val_eval):,}")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

metrics = pd.DataFrame([{
    "Model": "Seasonal Naive (7-day lag)",
    "Evaluation": "Validation",
    "MAE": mae,
    "RMSE": rmse,
    "WAPE_percent": wape,
    "Rows_evaluated": len(val_eval),
}])

metrics.to_csv(
    OUTPUT_DIR / "baseline_validation_metrics.csv",
    index=False
)

print("\nSaved train.csv, validation.csv, test.csv")
print("Saved baseline_validation_metrics.csv")
