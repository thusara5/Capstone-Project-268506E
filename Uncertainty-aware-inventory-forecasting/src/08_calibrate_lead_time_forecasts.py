
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_pinball_loss
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "data/raw/sales_data.csv"
OUTPUT_DIR = "results"

LEAD_TIME = 7
TARGET_COVERAGE = 0.80
ALPHA = 1 - TARGET_COVERAGE

QUANTILES = {
    "P10": 0.10,
    "P50": 0.50,
    "P90": 0.90
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load and sort dataset
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

all_dates = sorted(df["Date"].unique())

train_end = pd.Timestamp(
    all_dates[int(len(all_dates) * 0.70) - 1]
)

validation_end = pd.Timestamp(
    all_dates[int(len(all_dates) * 0.85) - 1]
)

dataset_end = pd.Timestamp(all_dates[-1])

# --------------------------------------------------
# 3. Historical feature engineering
# --------------------------------------------------

print("Creating historical features...")

grouped = df.groupby(
    ["Store ID", "Product ID"]
)["Demand"]

for lag in [1, 7, 14, 28]:
    df[f"demand_lag_{lag}"] = grouped.shift(lag)

df["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df["rolling_mean_28"] = grouped.transform(
    lambda x: x.shift(1).rolling(28).mean()
)

# --------------------------------------------------
# 4. Seven-day cumulative target
# --------------------------------------------------

print("Creating seven-day demand target...")

df["Target_7D"] = grouped.transform(
    lambda x: x.shift(-1).rolling(7).sum().shift(-6)
)

df["Target_End_Date"] = (
    df["Date"] + pd.Timedelta(days=LEAD_TIME)
)

# Calendar features
df["day_of_week"] = df["Date"].dt.day_of_week
df["month"] = df["Date"].dt.month

df["day_sin"] = np.sin(
    2 * np.pi * df["Date"].dt.day_of_year / 365.25
)

df["day_cos"] = np.cos(
    2 * np.pi * df["Date"].dt.day_of_year / 365.25
)

# Remove rows without sufficient history or future target
df = df.dropna(
    subset=[
        "demand_lag_1",
        "demand_lag_7",
        "demand_lag_14",
        "demand_lag_28",
        "rolling_mean_7",
        "rolling_mean_28",
        "Target_7D"
    ]
).copy()

# --------------------------------------------------
# 5. Chronological data split
# --------------------------------------------------

print("Preparing chronological split...")

train_df = df[
    df["Target_End_Date"] <= train_end
].copy()

validation_df = df[
    (df["Date"] > train_end) &
    (df["Target_End_Date"] <= validation_end)
].copy()

test_df = df[
    (df["Date"] > validation_end) &
    (df["Target_End_Date"] <= dataset_end)
].copy()

print(f"Training rows: {len(train_df)}")
print(f"Validation rows: {len(validation_df)}")
print(f"Test rows: {len(test_df)}")

# --------------------------------------------------
# 6. Define features
# --------------------------------------------------

categorical_features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Seasonality"
]

numerical_features = [
    "day_of_week",
    "month",
    "day_sin",
    "day_cos",
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "demand_lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

features = categorical_features + numerical_features

X_train = train_df[features]
y_train = train_df["Target_7D"]

X_validation = validation_df[features]
y_validation = validation_df["Target_7D"]

X_test = test_df[features]
y_test = test_df["Target_7D"]

# --------------------------------------------------
# 7. Train quantile models
# --------------------------------------------------

print("\nTraining quantile models...")

models = {}

for name, alpha in QUANTILES.items():

    print(f"Training {name}...")

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "regressor",
            GradientBoostingRegressor(
                loss="quantile",
                alpha=alpha,
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=10,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    models[name] = model

# --------------------------------------------------
# 8. Generate validation and test predictions
# --------------------------------------------------

print("\nGenerating predictions...")

validation_predictions = np.column_stack([
    models[name].predict(X_validation)
    for name in QUANTILES
])

test_predictions = np.column_stack([
    models[name].predict(X_test)
    for name in QUANTILES
])

# --------------------------------------------------
# 9. Correct quantile crossing
# --------------------------------------------------

print("Applying quantile ordering...")

# Sort each row to guarantee P10 <= P50 <= P90
validation_predictions = np.sort(
    validation_predictions,
    axis=1
)

test_predictions = np.sort(
    test_predictions,
    axis=1
)

# --------------------------------------------------
# 10. Conformal interval calibration
# --------------------------------------------------

print("\nCalibrating prediction intervals...")

val_lower = validation_predictions[:, 0]
val_upper = validation_predictions[:, 2]

# Nonconformity scores for central 80% interval
calibration_scores = np.maximum(
    val_lower - y_validation.to_numpy(),
    y_validation.to_numpy() - val_upper
)

n_calibration = len(calibration_scores)

# Finite-sample conformal quantile
rank = int(np.ceil(
    (n_calibration + 1) * TARGET_COVERAGE
))

rank = min(rank, n_calibration)

calibration_adjustment = np.sort(
    calibration_scores
)[rank - 1]

print(
    "Calibration adjustment:",
    round(float(calibration_adjustment), 4)
)

# --------------------------------------------------
# 11. Evaluate test predictions
# --------------------------------------------------

test_lower = test_predictions[:, 0]
test_median = test_predictions[:, 1]
test_upper = test_predictions[:, 2]

# Original test interval
original_coverage = (
    (y_test.to_numpy() >= test_lower) &
    (y_test.to_numpy() <= test_upper)
).mean() * 100

original_width = np.mean(
    test_upper - test_lower
)

# Calibrated interval
calibrated_lower = (
    test_lower - calibration_adjustment
)

calibrated_upper = (
    test_upper + calibration_adjustment
)

# Demand cannot be negative
calibrated_lower = np.maximum(
    calibrated_lower,
    0
)

calibrated_upper = np.maximum(
    calibrated_upper,
    calibrated_lower
)

calibrated_coverage = (
    (y_test.to_numpy() >= calibrated_lower) &
    (y_test.to_numpy() <= calibrated_upper)
).mean() * 100

calibrated_width = np.mean(
    calibrated_upper - calibrated_lower
)

# --------------------------------------------------
# 12. Median forecast performance
# --------------------------------------------------

mae = mean_absolute_error(
    y_test,
    test_median
)

rmse = np.sqrt(
    mean_squared_error(y_test, test_median)
)

wape = (
    np.abs(y_test.to_numpy() - test_median).sum()
    / np.abs(y_test.to_numpy()).sum()
) * 100

# Test pinball losses
pinball_results = []

for index, (name, alpha) in enumerate(QUANTILES.items()):

    loss = mean_pinball_loss(
        y_test,
        test_predictions[:, index],
        alpha=alpha
    )

    pinball_results.append({
        "Model": name,
        "Quantile": alpha,
        "Test_Pinball_Loss": loss
    })

# --------------------------------------------------
# 13. Save test predictions
# --------------------------------------------------

test_results = pd.DataFrame({
    "Forecast_Origin": test_df["Date"].values,
    "Target_End_Date": test_df["Target_End_Date"].values,
    "Store ID": test_df["Store ID"].values,
    "Product ID": test_df["Product ID"].values,
    "Actual_7D_Demand": y_test.values,
    "P10_Original": test_lower,
    "P50": test_median,
    "P90_Original": test_upper,
    "P10_Calibrated": calibrated_lower,
    "P90_Calibrated": calibrated_upper
})

test_results.to_csv(
    f"{OUTPUT_DIR}/calibrated_lead_time_test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 14. Save evaluation metrics
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Interval": "Original P10-P90",
        "Coverage_Percent": original_coverage,
        "Average_Width": original_width
    },
    {
        "Interval": "Calibrated P10-P90",
        "Coverage_Percent": calibrated_coverage,
        "Average_Width": calibrated_width
    }
])

comparison.to_csv(
    f"{OUTPUT_DIR}/calibration_comparison.csv",
    index=False
)

pd.DataFrame(pinball_results).to_csv(
    f"{OUTPUT_DIR}/calibrated_test_pinball_metrics.csv",
    index=False
)

pd.DataFrame([{
    "Lead_Time_Days": LEAD_TIME,
    "Target_Coverage_Percent": TARGET_COVERAGE * 100,
    "Calibration_Adjustment": calibration_adjustment,
    "P50_MAE": mae,
    "P50_RMSE": rmse,
    "P50_WAPE_Percent": wape,
    "Original_Coverage_Percent": original_coverage,
    "Calibrated_Coverage_Percent": calibrated_coverage,
    "Original_Interval_Width": original_width,
    "Calibrated_Interval_Width": calibrated_width
}]).to_csv(
    f"{OUTPUT_DIR}/calibrated_lead_time_metrics.csv",
    index=False
)

# --------------------------------------------------
# 15. Visualize calibrated test forecasts
# --------------------------------------------------

sample = test_results.sort_values(
    "Forecast_Origin"
).head(200)

plt.figure(figsize=(14, 6))

plt.plot(
    sample["Actual_7D_Demand"].values,
    label="Actual 7-Day Demand"
)

plt.plot(
    sample["P50"].values,
    label="P50 Forecast"
)

plt.fill_between(
    range(len(sample)),
    sample["P10_Calibrated"].values,
    sample["P90_Calibrated"].values,
    alpha=0.2,
    label="Calibrated P10-P90 Interval"
)

plt.title("Calibrated Seven-Day Demand Forecast")
plt.xlabel("Test Observations")
plt.ylabel("Seven-Day Demand")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/calibrated_lead_time_test.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 16. Display final results
# --------------------------------------------------

print("\n========== CALIBRATION RESULTS ==========")

print("\nTest Pinball Loss:")
print(pd.DataFrame(pinball_results).to_string(index=False))

print("\nP50 Test Performance:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

print("\nOriginal vs Calibrated Interval:")
print(comparison.to_string(index=False))

print("\nQuantile crossing after sorting: 0")

print("\nSaved:")
print("results/calibrated_lead_time_test_predictions.csv")
print("results/calibration_comparison.csv")
print("results/calibrated_test_pinball_metrics.csv")
print("results/calibrated_lead_time_metrics.csv")
print("results/calibrated_lead_time_test.png")