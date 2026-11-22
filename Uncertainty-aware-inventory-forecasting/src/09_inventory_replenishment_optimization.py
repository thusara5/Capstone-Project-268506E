"""Backtest three 7-day order-up-to inventory policies using existing forecasts.

Run from the project root:
    python src/09_inventory_replenishment_optimization.py

Policies:
1. Traditional: 28-day trailing mean daily demand x 7 days.
2. Point forecast: model P50 seven-day cumulative demand.
3. Uncertainty-aware: calibrated upper prediction bound (P90_Calibrated).

Simulation assumption: replenishment arrives immediately at the start of each
review day. This isolates the target-stock policy; it is NOT a supplier lead-
time simulation. The supplied dataset has no supplier lead time, MOQ, capacity,
unit holding cost, or stockout penalty fields.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/sales_data.csv"
PREDICTIONS = ROOT / "results/calibrated_lead_time_test_predictions.csv"
RESULTS = ROOT / "results"
KEYS = ["Store ID", "Product ID"]
LEAD_TIME_DAYS = 7
HISTORY_DAYS = 28


def load_inputs():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")
    if not PREDICTIONS.exists():
        raise FileNotFoundError(
            "Calibrated lead-time predictions not found. Run "
            "src/08_calibrate_lead_time_forecasts.py first."
        )
    raw = pd.read_csv(DATA, parse_dates=["Date"])
    pred = pd.read_csv(
        PREDICTIONS, parse_dates=["Forecast_Origin", "Target_End_Date"]
    )
    raw_required = {"Date", *KEYS, "Demand", "Inventory Level"}
    pred_required = {
        "Forecast_Origin", "Target_End_Date", *KEYS,
        "Actual_7D_Demand", "P50", "P90_Calibrated"
    }
    if missing := raw_required.difference(raw.columns):
        raise ValueError(f"Raw dataset missing columns: {sorted(missing)}")
    if missing := pred_required.difference(pred.columns):
        raise ValueError(f"Prediction file missing columns: {sorted(missing)}")
    raw = raw.sort_values(KEYS + ["Date"]).reset_index(drop=True)
    pred = pred.sort_values(["Forecast_Origin"] + KEYS).reset_index(drop=True)
    return raw, pred


def prepare_backtest_frame(raw, pred):
    if raw.duplicated(KEYS + ["Date"]).any():
        raise ValueError("Duplicate date/store/product keys in raw data.")
    if pred.duplicated(KEYS + ["Forecast_Origin"]).any():
        raise ValueError("Duplicate forecast-origin/store/product keys.")

    raw["Traditional_Daily_Mean_28D"] = (
        raw.groupby(KEYS, sort=False)["Demand"]
        .transform(lambda s: s.shift(1).rolling(HISTORY_DAYS,
                                                min_periods=HISTORY_DAYS).mean())
    )
    actual = raw[["Date", *KEYS, "Demand", "Inventory Level",
                  "Traditional_Daily_Mean_28D"]].rename(columns={
        "Date": "Forecast_Origin",
        "Demand": "Actual_Daily_Demand",
        "Inventory Level": "Observed_Inventory_Level",
    })
    frame = pred.merge(actual, on=["Forecast_Origin", *KEYS], how="left",
                       validate="one_to_one", indicator=True)
    if (frame["_merge"] != "both").any():
        raise ValueError("Some forecast rows do not match source observations.")
    frame = frame.drop(columns="_merge")
    required = ["Actual_Daily_Demand", "Observed_Inventory_Level",
                "Traditional_Daily_Mean_28D"]
    if frame[required].isna().any().any():
        raise ValueError("Missing daily demand, inventory, or 28-day history.")

    # Integrity check: verify supplied seven-day actual targets against raw data.
    lookup = raw.set_index(KEYS + ["Date"])["Demand"]
    for _, row in frame.iterrows():
        dates = pd.date_range(row["Forecast_Origin"] + pd.Timedelta(days=1),
                              row["Target_End_Date"], freq="D")
        observed_sum = sum(
            lookup.loc[(row["Store ID"], row["Product ID"], d)]
            for d in dates
        )
        if not np.isclose(observed_sum, row["Actual_7D_Demand"]):
            raise ValueError("Seven-day actual target does not match raw demand.")
    return frame


def simulate_policy(frame, raw, policy_name, target_column):
    """Simulate non-overlapping seven-day replenishment review cycles.

    At each review origin, replenish immediately up to the policy target, then
    allow seven days of demand to consume inventory before the next order.
    The initial on-hand balance comes from Inventory Level on the first test
    origin; closing stock carries forward between review cycles.
    """
    records = []
    daily_records = []
    demand_lookup = raw.set_index(KEYS + ["Date"])["Demand"]

    for (store, product), group in frame.groupby(KEYS, sort=True):
        group = group.sort_values("Forecast_Origin").reset_index(drop=True)
        on_hand = int(np.ceil(group.loc[0, "Observed_Inventory_Level"]))

        # Non-overlapping origins: day 0, day 7, day 14, ...
        review_rows = group.iloc[::LEAD_TIME_DAYS]
        for _, row in review_rows.iterrows():
            origin = row["Forecast_Origin"]
            target_end = row["Target_End_Date"]
            if target_end - origin != pd.Timedelta(days=LEAD_TIME_DAYS):
                raise ValueError("Unexpected forecast horizon in prediction file.")

            if target_column == "Traditional_Target":
                raw_target = (row["Traditional_Daily_Mean_28D"]
                              * LEAD_TIME_DAYS)
            else:
                raw_target = row[target_column]
            target = max(0, int(np.ceil(float(raw_target))))
            opening = on_hand
            order_qty = max(0, target - opening)
            on_hand += order_qty
            available_after_order = on_hand

            cycle_demand = 0
            cycle_fulfilled = 0
            cycle_lost = 0
            cycle_stockout_days = 0
            cycle_average_stock = []

            for demand_date in pd.date_range(
                origin + pd.Timedelta(days=1), target_end, freq="D"
            ):
                try:
                    demand = int(demand_lookup.loc[(store, product, demand_date)])
                except KeyError as exc:
                    raise ValueError(
                        f"Missing actual demand for {store}/{product} on {demand_date}."
                    ) from exc
                before_demand = on_hand
                fulfilled = min(on_hand, demand)
                lost = demand - fulfilled
                on_hand -= fulfilled

                cycle_demand += demand
                cycle_fulfilled += fulfilled
                cycle_lost += lost
                cycle_stockout_days += int(lost > 0)
                cycle_average_stock.append((before_demand + on_hand) / 2)

                daily_records.append({
                    "Policy": policy_name,
                    "Forecast_Origin": origin,
                    "Demand_Date": demand_date,
                    "Store ID": store,
                    "Product ID": product,
                    "Actual_Daily_Demand": demand,
                    "Opening_Inventory": before_demand,
                    "Units_Fulfilled": fulfilled,
                    "Unfulfilled_Demand": lost,
                    "Closing_Inventory": on_hand,
                })

            if not np.isclose(cycle_demand, row["Actual_7D_Demand"]):
                raise ValueError(
                    "Seven-day target does not match daily demand during simulation."
                )

            records.append({
                "Policy": policy_name,
                "Forecast_Origin": origin,
                "Target_End_Date": target_end,
                "Store ID": store,
                "Product ID": product,
                "Seven_Day_Forecast_Target": target,
                "Opening_Inventory": opening,
                "Order_Quantity": order_qty,
                "Available_Inventory_After_Order": available_after_order,
                "Actual_7D_Demand": cycle_demand,
                "Units_Fulfilled": cycle_fulfilled,
                "Unfulfilled_Demand": cycle_lost,
                "Stockout_Days": cycle_stockout_days,
                "Closing_Inventory": on_hand,
                "Average_Inventory": float(np.mean(cycle_average_stock)),
            })

    return pd.DataFrame(records), pd.DataFrame(daily_records)

def summarize(cycles):
    """Calculate service and inventory-efficiency measures by policy."""
    rows = []
    for policy, g in cycles.groupby("Policy", sort=False):
        demand = int(g.Actual_7D_Demand.sum())
        fulfilled = int(g.Units_Fulfilled.sum())
        lost = int(g.Unfulfilled_Demand.sum())
        ordered = int(g.Order_Quantity.sum())
        order_events = int((g.Order_Quantity > 0).sum())
        total_item_days = len(g) * LEAD_TIME_DAYS
        stockout_item_days = int(g.Stockout_Days.sum())
        rows.append({
            "Policy": policy,
            "Seven_Day_Cycles": len(g),
            "Total_Demand_Units": demand,
            "Units_Fulfilled": fulfilled,
            "Unfulfilled_Demand_Units": lost,
            "Fill_Rate_Percent": 100 * fulfilled / demand if demand else np.nan,
            "Stockout_Item_Days": stockout_item_days,
            "Stockout_Item_Day_Rate_Percent": (
                100 * stockout_item_days / total_item_days if total_item_days else np.nan
            ),
            "Total_Units_Ordered": ordered,
            "Order_Events": order_events,
            "Average_Order_Quantity": ordered / order_events if order_events else 0,
            "Average_On_Hand_Inventory": g.Average_Inventory.mean(),
            "Average_Ending_Inventory": g.Closing_Inventory.mean(),
        })
    return pd.DataFrame(rows)

def cost_sensitivity(cycles):
    """Illustrative relative-cost sensitivity; not actual monetary costing.

    Holding exposure is measured in unit-days. The shortage penalty is varied
    relative to the cost of holding one unit for one day.
    """
    base = cycles.groupby("Policy", sort=False).agg(
        Holding_Exposure_Unit_Days=("Average_Inventory",
                                    lambda values: float(values.sum() * LEAD_TIME_DAYS)),
        Unfulfilled_Demand_Units=("Unfulfilled_Demand", "sum"),
    ).reset_index()
    rows = []
    for penalty_ratio in [1, 5, 10, 20, 50, 100]:
        scenario = base.copy()
        scenario["Shortage_Penalty_to_Holding_Cost_Ratio"] = penalty_ratio
        scenario["Illustrative_Relative_Cost"] = (
            scenario["Holding_Exposure_Unit_Days"]
            + penalty_ratio * scenario["Unfulfilled_Demand_Units"]
        )
        scenario["Selected_Policy"] = (
            scenario["Illustrative_Relative_Cost"].idxmin()
            == scenario.index
        )
        rows.append(scenario)
    return pd.concat(rows, ignore_index=True)


def save_cost_sensitivity_plot(sensitivity, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    for policy, group in sensitivity.groupby("Policy", sort=False):
        ax.plot(
            group["Shortage_Penalty_to_Holding_Cost_Ratio"],
            group["Illustrative_Relative_Cost"],
            marker="o", label=policy
        )
    ax.set_xlabel("Shortage penalty / holding cost ratio (illustrative)")
    ax.set_ylabel("Illustrative relative cost (unit-day equivalents)")
    ax.set_title("Sensitivity of Replenishment Policy Cost to Shortage Penalty")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def save_plot(summary, path):
    labels = summary["Policy"].tolist()
    x = np.arange(len(labels))
    width = 0.36
    fig, ax1 = plt.subplots(figsize=(11, 6))
    b1 = ax1.bar(x - width / 2, summary.Fill_Rate_Percent, width,
                 label="Fill rate (%)")
    ax1.set_ylabel("Fill rate (%)")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=10, ha="right")
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + width / 2, summary.Average_On_Hand_Inventory, width,
                 label="Average on-hand inventory (units)", alpha=0.75)
    ax2.set_ylabel("Average on-hand inventory (units)")
    ax1.set_title("Seven-Day Inventory Replenishment Policy Comparison")
    ax1.legend([b1, b2], [b1.get_label(), b2.get_label()], loc="best")
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw, pred = load_inputs()
    frame = prepare_backtest_frame(raw, pred)
    first_date = frame.Forecast_Origin.min()
    first_rows = frame[frame.Forecast_Origin == first_date].groupby(KEYS).size()
    expected = raw[KEYS].drop_duplicates().shape[0]
    if len(first_rows) != expected or not (first_rows == 1).all():
        raise ValueError("First test date must contain one row per item/store.")

    policies = [
        ("Traditional 28-Day Moving Average", "Traditional_Target"),
        ("Point Forecast (P50)", "P50"),
        ("Uncertainty-Aware (Calibrated Upper Bound)", "P90_Calibrated"),
    ]
    cycle_frames = []
    daily_frames = []
    for name, column in policies:
        print(f"Simulating: {name}")
        cycles, daily = simulate_policy(frame, raw, name, column)
        cycle_frames.append(cycles)
        daily_frames.append(daily)

    cycles = pd.concat(cycle_frames, ignore_index=True)
    daily = pd.concat(daily_frames, ignore_index=True)
    summary = summarize(cycles)
    sensitivity = cost_sensitivity(cycles)
    cycle_path = RESULTS / "inventory_policy_cycle_simulation.csv"
    daily_path = RESULTS / "inventory_policy_daily_simulation.csv"
    summary_path = RESULTS / "inventory_policy_comparison.csv"
    plot_path = RESULTS / "inventory_policy_comparison.png"
    sensitivity_path = RESULTS / "inventory_cost_sensitivity.csv"
    sensitivity_plot_path = RESULTS / "inventory_cost_sensitivity.png"
    cycles.to_csv(cycle_path, index=False)
    daily.to_csv(daily_path, index=False)
    summary.to_csv(summary_path, index=False)
    sensitivity.to_csv(sensitivity_path, index=False)
    save_plot(summary, plot_path)
    save_cost_sensitivity_plot(sensitivity, sensitivity_plot_path)

    print("\n=== INVENTORY POLICY COMPARISON ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved: {summary_path}\nSaved: {cycle_path}\n"
          f"Saved: {daily_path}\nSaved: {plot_path}\n"
          f"Saved: {sensitivity_path}\nSaved: {sensitivity_plot_path}")
    print("\n=== ILLUSTRATIVE COST SENSITIVITY ===")
    print(sensitivity.round(2).to_string(index=False))
    print("\nASSUMPTION: The simulation uses non-overlapping seven-day review "
          "cycles. Orders arrive immediately at the start of each cycle; no "
          "reorder is made during the following seven days. This is not a "
          "supplier delivery lead-time simulation and excludes MOQ, capacity "
          "and monetary holding/stockout costs.")


if __name__ == "__main__":
    main()
