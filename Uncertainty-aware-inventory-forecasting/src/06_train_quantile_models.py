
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

os.makedirs(OUTPUT_DIR, exist_ok=True)

QUANTILES = {
    "P10": 0.10,
    "P50": 0.50,
    "P90": 0.90
}

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

# --------------------------------------------------
# 3. Feature engineering
# --------------------------------------------------

print("Creating forecasting features...")

grouped = df.groupby(
    ["Store ID", "Product ID"]
)["Demand"]

# Historical demand features
for lag in [1, 7, 14, 28]:
    df[f"demand_lag_{lag}"] = grouped.shift(lag)

# Rolling averages must use previous days only
df["rolling_mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df["rolling_mean_28"] = grouped.transform(
    lambda x: x.shift(1).rolling(28).mean()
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

# Remove rows without sufficient historical data
df = df.dropna().copy()

# --------------------------------------------------
# 4. Chronological train-validation split
# --------------------------------------------------

print("Preparing chronological split...")

all_dates = sorted(pd.to_datetime(
    pd.read_csv(DATA_PATH)["Date"].unique()
))

train_end = all_dates[int(len(all_dates) * 0.70) - 1]
validation_end = all_dates[int(len(all_dates) * 0.85) - 1]

train_df = df[df["Date"] <= train_end].copy()

validation_df = df[
    (df["Date"] > train_end) &
    (df["Date"] <= validation_end)
].copy()

print(f"Training rows: {len(train_df)}")
print(f"Validation rows: {len(validation_df)}")
print(f"Training end: {train_end}")
print(
    "Validation period:",
    validation_df["Date"].min(),
    "to",
    validation_df["Date"].max()
)

# --------------------------------------------------
# 5. Select features and target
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
y_train = train_df["Demand"]

X_validation = validation_df[features]
y_validation = validation_df["Demand"]

# --------------------------------------------------
# 6. Train quantile models
# --------------------------------------------------

print("\nTraining quantile models...")

predictions = pd.DataFrame({
    "Date": validation_df["Date"].values,
    "Store ID": validation_df["Store ID"].values,
    "Product ID": validation_df["Product ID"].values,
    "Actual_Demand": y_validation.values
})

metrics = []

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

    metrics.append({
        "Model": name,
        "Quantile": alpha,
        "Pinball_Loss": pinball
    })

# --------------------------------------------------
# 7. Evaluate median forecast
# --------------------------------------------------

p50 = predictions["P50"]
actual = predictions["Actual_Demand"]

mae = mean_absolute_error(actual, p50)

rmse = np.sqrt(
    mean_squared_error(actual, p50)
)

wape = (
    np.abs(actual - p50).sum() /
    np.abs(actual).sum()
) * 100

# --------------------------------------------------
# 8. Evaluate prediction interval
# --------------------------------------------------

p10 = predictions["P10"]
p90 = predictions["P90"]

interval_coverage = (
    (actual >= p10) &
    (actual <= p90)
).mean() * 100

average_interval_width = (
    p90 - p10
).mean()

crossing_count = (
    (p10 > p50) | (p50 > p90)
).sum()

interval_metrics = {
    "P50_MAE": mae,
    "P50_RMSE": rmse,
    "P50_WAPE_Percent": wape,
    "P10_P90_Coverage_Percent": interval_coverage,
    "Average_Interval_Width": average_interval_width,
    "Quantile_Crossing_Count": int(crossing_count)
}

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    f"{OUTPUT_DIR}/quantile_pinball_metrics.csv",
    index=False
)

pd.DataFrame(
    [interval_metrics]
).to_csv(
    f"{OUTPUT_DIR}/quantile_interval_metrics.csv",
    index=False
)

predictions.to_csv(
    f"{OUTPUT_DIR}/quantile_validation_predictions.csv",
    index=False
)

# --------------------------------------------------
# 10. Visualize predictions
# --------------------------------------------------

sample = predictions.sort_values("Date").head(200)

plt.figure(figsize=(14, 6))

plt.plot(
    sample["Actual_Demand"].values,
    label="Actual Demand"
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

plt.title("Quantile Demand Forecasting")
plt.xlabel("Validation Observations")
plt.ylabel("Demand")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/quantile_forecast_sample.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. Display final results
# --------------------------------------------------

print("\n========== QUANTILE FORECAST RESULTS ==========")

print("\nPinball Loss:")
print(metrics_df.to_string(index=False))

print("\nP50 Forecast Performance:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

print("\nPrediction Interval Performance:")
print(f"P10-P90 Coverage: {interval_coverage:.2f}%")
print(f"Average Interval Width: {average_interval_width:.2f}")
print(f"Quantile Crossing Count: {crossing_count}")

print("\nSaved:")
print("results/quantile_pinball_metrics.csv")
print("results/quantile_interval_metrics.csv")
print("results/quantile_validation_predictions.csv")
print("results/quantile_forecast_sample.png")
