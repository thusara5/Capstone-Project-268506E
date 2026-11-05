
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
DATA_PATH = Path("data/raw/sales_data.csv")
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load data and create leakage-aware features
# --------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="raise")

df = df.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

groups = df.groupby(["Store ID", "Product ID"])["Demand"]

# Historical demand only: shift before rolling
for lag in [1, 7, 14, 28]:
    df[f"demand_lag_{lag}"] = groups.shift(lag)

df["rolling_mean_7"] = groups.transform(
    lambda s: s.shift(1).rolling(7).mean()
)

df["rolling_mean_28"] = groups.transform(
    lambda s: s.shift(1).rolling(28).mean()
)

# Calendar features known at forecast time
df["day_of_week"] = df["Date"].dt.dayofweek
df["month"] = df["Date"].dt.month
df["day_of_year"] = df["Date"].dt.dayofyear

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365.25
)
df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365.25
)

# --------------------------------------------------
# 3. Select model inputs
# --------------------------------------------------
categorical_features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Seasonality",
]

numeric_features = [
    "day_of_week",
    "month",
    "day_sin",
    "day_cos",
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "demand_lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]

feature_columns = categorical_features + numeric_features

# Early rows lack sufficient historical lags
model_df = df.dropna(
    subset=feature_columns + ["Demand"]
).copy()

# Match the date boundaries established in the split step
dates = np.array(sorted(df["Date"].unique()))
train_end = int(len(dates) * 0.70)
validation_end = int(len(dates) * 0.85)

train_end_date = pd.Timestamp(dates[train_end - 1])
validation_end_date = pd.Timestamp(dates[validation_end - 1])

train = model_df[model_df["Date"] <= train_end_date].copy()
validation = model_df[
    (model_df["Date"] > train_end_date)
    & (model_df["Date"] <= validation_end_date)
].copy()

X_train = train[feature_columns]
y_train = train["Demand"]

X_val = validation[feature_columns]
y_val = validation["Demand"]

print("Training rows:", len(train))
print("Validation rows:", len(validation))
print("Training end:", train["Date"].max())
print("Validation end:", validation["Date"].max())

# --------------------------------------------------
# 4. Build and train the Random Forest pipeline
# --------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        ("numeric", "passthrough", numeric_features),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# --------------------------------------------------
# 5. Evaluate on validation only
# --------------------------------------------------
predictions = model.predict(X_val)

mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))
wape = (
    np.abs(y_val.to_numpy() - predictions).sum()
    / np.abs(y_val.to_numpy()).sum()
) * 100

print("\n--- RANDOM FOREST VALIDATION RESULTS ---")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"WAPE: {wape:.2f}%")

# Save metrics
metrics = pd.DataFrame([{
    "Model": "Random Forest",
    "Evaluation": "Validation",
    "MAE": mae,
    "RMSE": rmse,
    "WAPE_percent": wape,
    "Rows_evaluated": len(validation),
}])

metrics.to_csv(
    OUTPUT_DIR / "random_forest_validation_metrics.csv",
    index=False,
)

# Save validation predictions for analysis
prediction_output = validation[
    ["Date", "Store ID", "Product ID", "Demand"]
].copy()

prediction_output["Predicted_Demand"] = predictions
prediction_output.to_csv(
    OUTPUT_DIR / "random_forest_validation_predictions.csv",
    index=False,
)

print("\nSaved validation metrics and predictions in results/.")
