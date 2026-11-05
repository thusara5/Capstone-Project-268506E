
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# Load the validation predictions and original data
data = pd.read_csv("data/raw/sales_data.csv")
data["Date"] = pd.to_datetime(data["Date"])

# Rebuild the same lag and calendar features
data = data.sort_values(
    ["Store ID", "Product ID", "Date"]
).reset_index(drop=True)

grouped = data.groupby(["Store ID", "Product ID"])["Demand"]

for lag in [1, 7, 14, 28]:
    data[f"demand_lag_{lag}"] = grouped.shift(lag)

data["rolling_mean_7"] = grouped.transform(
    lambda s: s.shift(1).rolling(7).mean()
)
data["rolling_mean_28"] = grouped.transform(
    lambda s: s.shift(1).rolling(28).mean()
)

data["day_of_week"] = data["Date"].dt.dayofweek
data["month"] = data["Date"].dt.month
data["day_of_year"] = data["Date"].dt.dayofyear
import numpy as np

data["day_sin"] = np.sin(
    2 * np.pi * data["day_of_year"] / 365.25
)
data["day_cos"] = np.cos(
    2 * np.pi * data["day_of_year"] / 365.25
)

categorical = [
    "Store ID", "Product ID", "Category", "Region", "Seasonality"
]
numeric = [
    "day_of_week", "month", "day_sin", "day_cos",
    "demand_lag_1", "demand_lag_7", "demand_lag_14",
    "demand_lag_28", "rolling_mean_7", "rolling_mean_28"
]
features = categorical + numeric

data = data.dropna(subset=features + ["Demand"])

dates = np.array(sorted(data["Date"].unique()))
all_dates = np.array(sorted(pd.to_datetime(
    pd.read_csv("data/raw/sales_data.csv")["Date"]
).unique()))

train_end = pd.Timestamp(all_dates[int(len(all_dates) * 0.70) - 1])
val_end = pd.Timestamp(all_dates[int(len(all_dates) * 0.85) - 1])

train = data[data["Date"] <= train_end]
val = data[(data["Date"] > train_end) & (data["Date"] <= val_end)]

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

model = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric)
    ])),
    ("regressor", RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(train[features], train["Demand"])

# Permutation importance measures validation MAE increase
result = permutation_importance(
    model,
    val[features],
    val["Demand"],
    scoring="neg_mean_absolute_error",
    n_repeats=3,
    random_state=42,
    n_jobs=-1
)

importance = pd.DataFrame({
    "Feature": features,
    "Importance": result.importances_mean
}).sort_values("Importance", ascending=False)

Path("results").mkdir(exist_ok=True)
importance.to_csv("results/feature_importance.csv", index=False)

print("\n--- TOP 10 FEATURES ---")
print(importance.head(10).to_string(index=False))

top = importance.head(10).sort_values("Importance")
plt.figure(figsize=(9, 6))
plt.barh(top["Feature"], top["Importance"])
plt.xlabel("Increase in validation MAE when shuffled")
plt.title("Random Forest: Permutation Feature Importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150)
plt.close()

print("\nSaved results/feature_importance.csv")
print("Saved results/feature_importance.png")
