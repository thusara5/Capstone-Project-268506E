"""Final seven-day forecasting experiment. Run from any working directory."""
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_pinball_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CAT = ['Store ID', 'Product ID', 'Category', 'Region', 'Seasonality']
NUM = ['day_of_week', 'month', 'day_sin', 'day_cos', 'demand_lag_1', 'demand_lag_7', 'demand_lag_14', 'demand_lag_28', 'rolling_mean_7', 'rolling_mean_28']
FEATURES = CAT + NUM
KEYS = ['Store ID', 'Product ID']
QUANTILES = {'P10': .1, 'P50': .5, 'P90': .9}


def prepare(path):
    df = pd.read_csv(path, parse_dates=['Date']).sort_values(KEYS + ['Date']).reset_index(drop=True)
    if df[KEYS + ['Date', 'Demand'] + CAT[2:]].isna().any().any() or df.duplicated(KEYS + ['Date']).any():
        raise ValueError('Missing values or duplicate keys in required data')
    if (df['Demand'] < 0).any() or not np.isfinite(df['Demand']).all():
        raise ValueError('Invalid demand')
    if not df.groupby(KEYS)['Date'].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Non-contiguous daily series')
    dates = sorted(df.Date.unique())
    train_end, val_end, end = [pd.Timestamp(dates[i]) for i in (int(len(dates)*.70)-1, int(len(dates)*.85)-1, -1)]
    g = df.groupby(KEYS)['Demand']
    for lag in (1, 7, 14, 28):
        df[f'demand_lag_{lag}'] = g.shift(lag)
    for w in (7, 28):
        df[f'rolling_mean_{w}'] = g.transform(lambda s: s.shift(1).rolling(w).mean())
    df['Target_7D'] = g.transform(lambda s: s.shift(-1).rolling(7).sum().shift(-6))
    # Strictly historical seven-day seasonal repetition: t-7 through t-1.
    df['Seasonal_Naive'] = 7 * df['rolling_mean_7']
    df['Target_End_Date'] = df.Date + pd.Timedelta(days=7)
    df['day_of_week'] = df.Date.dt.day_of_week
    df['month'] = df.Date.dt.month
    angle = 2*np.pi*df.Date.dt.day_of_year/365.25
    df['day_sin'], df['day_cos'] = np.sin(angle), np.cos(angle)
    df = df.dropna(subset=FEATURES + ['Target_7D'])
    train = df[df.Target_End_Date <= train_end].copy()
    val = df[(df.Date > train_end) & (df.Target_End_Date <= val_end)].copy()
    test = df[(df.Date > val_end) & (df.Target_End_Date <= end)].copy()
    if min(map(len, (train,val,test))) == 0:
        raise ValueError('Empty chronological partition')
    return train, val, test


def pipeline(estimator):
    return Pipeline([('preprocessing', ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore'), CAT), ('numerical', 'passthrough', NUM)])), ('regressor', estimator)])


def metrics(y, p):
    return {'MAE': mean_absolute_error(y,p), 'RMSE': np.sqrt(mean_squared_error(y,p)), 'WAPE_Percent': 100*np.abs(y-p).sum()/np.abs(y).sum() if np.abs(y).sum() else np.nan}


def main():
    out = ROOT/'results'/'final_training'; out.mkdir(parents=True, exist_ok=True)
    modeldir = ROOT/'models'; modeldir.mkdir(exist_ok=True)
    train,val,test = prepare(ROOT/'data/raw/sales_data.csv')
    print('Training / validation / test:', len(train),len(val),len(test), flush=True)
    estimators = {'Random_Forest': RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1)}
    estimators.update({name: GradientBoostingRegressor(loss='quantile', alpha=q, n_estimators=150, learning_rate=.05, max_depth=3, min_samples_leaf=10, random_state=42) for name,q in QUANTILES.items()})
    models = {}
    for name, estimator in estimators.items():
        print('Training',name,flush=True)
        models[name] = pipeline(estimator).fit(train[FEATURES],train.Target_7D)
        filename = 'random_forest_7day.joblib' if name=='Random_Forest' else f'quantile_{name.lower()}.joblib'
        joblib.dump(models[name], modeldir/filename, compress=3)
    def predict_quantiles(frame):
        raw = np.column_stack([models[n].predict(frame[FEATURES]) for n in QUANTILES])
        crossings = int(np.sum(np.any(np.diff(raw,axis=1)<0,axis=1)))
        return np.maximum(0,np.sort(raw,axis=1)),crossings
    vp, vc = predict_quantiles(val)
    tp, tc = predict_quantiles(test)
    yv, yt = val.Target_7D.to_numpy(), test.Target_7D.to_numpy()
    scores = np.maximum(vp[:,0]-yv,yv-vp[:,2])
    rank = min(len(scores), math.ceil((len(scores)+1)*.8))
    adjustment = max(0.,float(np.sort(scores)[rank-1]))
    lower, upper = np.maximum(0,tp[:,0]-adjustment),tp[:,2]+adjustment
    rf = np.maximum(0,models['Random_Forest'].predict(test[FEATURES]))
    baseline = test.Seasonal_Naive.to_numpy()
    comparison = pd.DataFrame([{'Model':n, **metrics(yt,p)} for n,p in [('Seasonal Naive',baseline),('Random Forest',rf),('Quantile P50',tp[:,1])]])
    comparison.to_csv(out/'model_comparison.csv',index=False)
    intervals = pd.DataFrame([{'Interval':n,'Coverage_Percent':100*np.mean((yt>=l)&(yt<=u)),'Average_Width':np.mean(u-l)} for n,l,u in [('Original',tp[:,0],tp[:,2]),('Calibrated',lower,upper)]])
    intervals.to_csv(out/'calibration_comparison.csv',index=False)
    pd.DataFrame([{'Model':n,'Quantile':q,'Test_Pinball_Loss':mean_pinball_loss(yt,tp[:,i],alpha=q)} for i,(n,q) in enumerate(QUANTILES.items())]).to_csv(out/'pinball_metrics.csv',index=False)
    pred = test[['Date','Target_End_Date']+KEYS].rename(columns={'Date':'Forecast_Origin'}).copy()
    for name,values in {'Actual_7D_Demand':yt,'Seasonal_Naive':baseline,'Random_Forest':rf,'P10_Original':tp[:,0],'P50':tp[:,1],'P90_Original':tp[:,2],'P10_Calibrated':lower,'P90_Calibrated':upper}.items(): pred[name]=values
    pred.to_csv(out/'calibrated_lead_time_test_predictions.csv',index=False)
    metadata = {'lead_time_days':7,'target_coverage':.8,'calibration_adjustment':adjustment,'features':FEATURES,'sklearn_version':sklearn.__version__,'validation_crossings_before_sort':vc,'test_crossings_before_sort':tc,'partitions':{n:{'rows':len(f),'first_origin':str(f.Date.min().date()),'last_target':str(f.Target_End_Date.max().date())} for n,f in [('train',train),('validation',val),('test',test)]}}
    (modeldir/'calibration_parameters.json').write_text(json.dumps(metadata,indent=2))
    # Verify saved pipeline can reproduce the original prediction.
    np.testing.assert_allclose(joblib.load(modeldir/'quantile_p50.joblib').predict(test[FEATURES].head(10)),models['P50'].predict(test[FEATURES].head(10)))
    ax=comparison.plot.bar(x='Model',y='MAE',legend=False,rot=0); ax.set_ylabel('Seven-day MAE'); ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=200); plt.close(ax.figure)
    print('\n',comparison.to_string(index=False),'\n',intervals.to_string(index=False), '\nCalibration adjustment:',adjustment,'\nSaved:',out,flush=True)

if __name__=='__main__':
    main()
