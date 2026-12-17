"""Shared decision calculations for the dashboard and research scripts."""
import math
import numpy as np
import pandas as pd


def recommendation(median, upper, multiplier, on_hand, outstanding):
    median, upper, multiplier, on_hand, outstanding = map(float, (median, upper, multiplier, on_hand, outstanding))
    if not all(math.isfinite(v) and v >= 0 for v in (median, upper, multiplier, on_hand, outstanding)) or upper < median:
        raise ValueError('Invalid inventory inputs')
    safety = multiplier * (upper - median)
    target = median + safety
    position = on_hand + outstanding
    return safety, target, position, max(0, math.ceil(target-position))


def ordered_quantiles(values):
    a = np.asarray(values, dtype=float)
    if a.ndim == 0 or a.shape[-1] != 3 or not np.isfinite(a).all():
        raise ValueError('Expected three finite quantiles per forecast')
    return np.maximum(0, np.sort(a, axis=-1))


def calibration_adjustment(predictions, actual, coverage=.8):
    p = np.asarray(predictions, dtype=float); y = np.asarray(actual, dtype=float)
    if p.shape != (len(y), 3) or not len(y) or y.ndim != 1 or not np.isfinite(p).all() or not np.isfinite(y).all() or not 0 < coverage < 1:
        raise ValueError('Invalid calibration inputs')
    scores = np.maximum(p[:,0]-y, y-p[:,2])
    rank = min(len(scores), math.ceil((len(scores)+1)*coverage))
    return max(0., float(np.sort(scores)[rank-1]))


def live_features(hist, origin, season):
    origin = pd.Timestamp(origin).normalize()
    h = hist.copy(); h['Date'] = pd.to_datetime(h.Date)
    h = h[h.Date < origin].sort_values('Date')
    keys = ['Store ID','Product ID']
    if h.empty or len(h[keys].drop_duplicates()) != 1 or h.Date.duplicated().any():
        raise ValueError('Expected one store-product history with unique dates')
    h = h.tail(28)
    expected = pd.date_range(origin-pd.Timedelta(days=28), periods=28)
    if not pd.DatetimeIndex(h.Date).equals(expected):
        raise ValueError('Need 28 consecutive days immediately before forecast origin')
    demand = h.Demand.to_numpy(dtype=float)
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError('Invalid historical demand')
    row = {k:h.iloc[-1][k] for k in keys+['Category','Region']}
    row['Seasonality'] = season
    angle = 2 * np.pi * origin.day_of_year / 365.25

    row.update(
        day_of_week=origin.day_of_week,
        month=origin.month,
        day_sin=np.sin(angle),
        day_cos=np.cos(angle)
    )

    row.update({
        f'demand_lag_{k}': demand[-k]
        for k in (1, 7, 14, 28)
    })

    row.update({
        f'rolling_mean_{k}': demand[-k:].mean()
        for k in (7, 28)
    })

    return pd.DataFrame([row])


def evaluate_scenarios(df, holding, shortage, target):
    holding, shortage, target = map(float,(holding,shortage,target))
    if not all(math.isfinite(v) and v >= 0 for v in (holding,shortage,target)) or target > 100:
        raise ValueError('Invalid scenario weights or target')
    x = df.copy()
    x['Scenario_Cost'] = holding*x.Holding_Exposure_Unit_Days + shortage*x.Unfulfilled
    x['Feasible'] = x.Fill_Rate_Percent >= target
    feasible = x[x.Feasible].sort_values(['Scenario_Cost','Fill_Rate_Percent','Policy'],ascending=[True,False,True])
    return x, feasible
