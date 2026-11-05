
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

QUANTILES = {
    "P10": 0.10,
    "P50": 0.50,
    "P90": 0.90
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

all_dates = sorted(df["Date"].unique())

# --------------------------------------------------
# 3. Create historical features
# --------------------------------------------------

print("Creating historical demand features...")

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
# 4. Create future 7-day demand target
# --------------------------------------------------

print("Creating 7-day cumulative demand target...")

df["Target_7D"] = grouped.transform(
    lambda x: x.shift(-1).rolling(7).sum().shift(-6)
)

# Forecast origin date and target end date
df["Target_End_Date"] = (
    df["Date"] + pd.Timedelta(days=LEAD_TIME)
)

# Calendar features available at forecast origin
df["day_of_week"] = df["Date"].dt.day_of_week
df["month"] = df["Date"].dt.month

df["day_sin"] = np.sin(
    2 * np.pi * df["Date"].dt.day_of_year / 365.25
)

df["day_cos"] = np.cos(
    2 * np.pi * df["Date"].dt.day_of_year / 365.25
)

# --------------------------------------------------
# 5. Chronological train-validation-test split
# --------------------------------------------------

print("Preparing chronological data split...")

train_end = pd.Timestamp(all_dates[int(len(all_dates) * 0.70) - 1])
validation_end = pd.Timestamp(all_dates[int(len(all_dates) * 0.85) - 1])
dataset_end = pd.Timestamp(all_dates[-1])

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

# Training target must finish within training period
train_df = df[
    df["Target_End_Date"] <= train_end
].copy()

# Validation target must finish within validation period
validation_df = df[
    (df["Date"] > train_end) &
    (df["Target_End_Date"] <= validation_end)
].copy()

# Test target must finish within test period
test_df = df[
    (df["Date"] > validation_end) &
    (df["Target_End_Date"] <= dataset_end)
].copy()

print(f"Training rows: {len(train_df)}")
print(f"Validation rows: {len(validation_df)}")
print(f"Test rows: {len(test_df)}")

print(f"Training target end: {train_end.date()}")
print(
    "Validation forecast origins:",
    validation_df["Date"].min().date(),
    "to",
    validation_df["Date"].max().date()
)

print(
    "Test forecast origins:",
    test_df["Date"].min().date(),
    "to",
    test_df["Date"].max().date()
)

# --------------------------------------------------
# 6. Select features and target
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

# --------------------------------------------------
# 7. Train quantile models
# --------------------------------------------------

print("\nTraining 7-day quantile models...")

predictions = pd.DataFrame({
    "Forecast_Origin": validation_df["Date"].values,
    "Target_End_Date": validation_df["Target_End_Date"].values,
    "Store ID": validation_df["Store ID"].values,
    "Product ID": validation_df["Product ID"].values,
    "Actual_7D_Demand": y_validation.values
})

pinball_results = []

for name, alpha in QUANTILES.items():

    print(f"\nTraining {name} model...")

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

    predicted = model.predict(X_validation)

    predictions[name] = predicted

    pinball = mean_pinball_loss(
        y_validation,
        predicted,
        alpha=alpha
    )

    print(f"{name} Pinball Loss: {pinball:.4f}")

    pinball_results.append({
        "Model": name,
        "Quantile": alpha,
        "Pinball_Loss": pinball
    })

# --------------------------------------------------
# 8. Evaluate median forecast
# --------------------------------------------------

actual = predictions["Actual_7D_Demand"]
p50 = predictions["P50"]

mae = mean_absolute_error(actual, p50)

rmse = np.sqrt(
    mean_squared_error(actual, p50)
)

wape = (
    np.abs(actual - p50).sum() /
    np.abs(actual).sum()
) * 100

# --------------------------------------------------
# 9. Evaluate prediction interval
# --------------------------------------------------

p10 = predictions["P10"]
p90 = predictions["P90"]

coverage = (
    (actual >= p10) &
    (actual <= p90)
).mean() * 100

average_width = (p90 - p10).mean()

crossing_count = (
    (p10 > p50) | (p50 > p90)
).sum()

interval_results = {
    "Lead_Time_Days": LEAD_TIME,
    "P50_MAE": mae,
    "P50_RMSE": rmse,
    "P50_WAPE_Percent": wape,
    "P10_P90_Coverage_Percent": coverage,
    "Average_Interval_Width": average_width,
    "Quantile_Crossing_Count": int(crossing_count)
}

# --------------------------------------------------
# 10. Save validation results
# --------------------------------------------------

pd.DataFrame(pinball_results).to_csv(
    f"{OUTPUT_DIR}/lead_time_pinball_metrics.csv",
    index=False
)

pd.DataFrame([interval_results]).to_csv(
    f"{OUTPUT_DIR}/lead_time_interval_metrics.csv",
    index=False
)

predictions.to_csv(
    f"{OUTPUT_DIR}/lead_time_validation_predictions.csv",
    index=False
)

# --------------------------------------------------
# 11. Visualize sample forecasts
# --------------------------------------------------

sample = predictions.sort_values(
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
    sample["P10"].values,
    sample["P90"].values,
    alpha=0.2,
    label="P10-P90 Prediction Interval"
)

plt.title("Seven-Day Cumulative Demand Forecast")
plt.xlabel("Validation Observations")
plt.ylabel("Total Demand Over 7 Days")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/lead_time_forecast_sample.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 12. Display results
# --------------------------------------------------

print("\n========== 7-DAY FORECAST RESULTS ==========")

print("\nPinball Loss:")
print(pd.DataFrame(pinball_results).to_string(index=False))

print("\nP50 Forecast Performance:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

print("\nPrediction Interval Performance:")
print(f"P10-P90 Coverage: {coverage:.2f}%")
print(f"Average Interval Width: {average_width:.2f}")
print(f"Quantile Crossing Count: {crossing_count}")

print("\nSaved:")
print("results/lead_time_pinball_metrics.csv")
print("results/lead_time_interval_metrics.csv")
print("results/lead_time_validation_predictions.csv")
print("results/lead_time_forecast_sample.png")
