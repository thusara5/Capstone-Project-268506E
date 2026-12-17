import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from decision_utils import recommendation, live_features, ordered_quantiles, evaluate_scenarios
ROOT = (
    Path(__file__).resolve().parents[1]
    / "Uncertainty-aware-inventory-forecasting"
)

def test_order():
    assert recommendation(643.4, 885, .75, 100, 50)[3] == 675
    assert recommendation(643.4, 885, .75, 1000, 0)[3] == 0
    assert recommendation(643.4, 885, 0, 0, 0)[3] == 644

def history():
    return pd.DataFrame({'Date':pd.date_range('2024-01-01', periods=30), 'Demand':range(1,31), 'Store ID':'S001','Product ID':'P0001','Category':'A','Region':'B'})

def test_features():
    x=live_features(history(),pd.Timestamp('2024-01-29'),'Winter').iloc[0]
    assert x.demand_lag_1==28 and x.demand_lag_7==22 and x.demand_lag_28==1
    assert x.rolling_mean_7==25 and x.rolling_mean_28==14.5

def test_missing_history():
    with pytest.raises(ValueError): live_features(history().drop(5),pd.Timestamp('2024-01-29'),'Winter')

def test_quantiles():
    np.testing.assert_array_equal(ordered_quantiles([10,-2,5]),[0,5,10])

def test_scenarios():
    df=pd.read_csv(ROOT/'results/scenario_analysis/buffer_comparison.csv')
    _, f=evaluate_scenarios(df,1,20,0)
    assert f.iloc[0].Policy=='Buffer_0.50' and f.iloc[0].Scenario_Cost==3031482
    _, f=evaluate_scenarios(df,1,20,95)
    assert f.iloc[0].Policy=='Buffer_0.75' and f.iloc[0].Scenario_Cost==3047780
    assert evaluate_scenarios(df,1,20,100)[1].empty

def test_saved_intervals():
    p=pd.read_csv(ROOT/'results/final_training/calibrated_lead_time_test_predictions.csv')
    assert len(p)==10700
    assert (p.P10_Calibrated<=p.P50).all() and (p.P50<=p.P90_Calibrated).all()
    assert np.mean(p.Actual_7D_Demand.between(p.P10_Calibrated,p.P90_Calibrated))==pytest.approx(.72990654)
