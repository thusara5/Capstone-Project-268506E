"""Evaluate frozen seven-day predictions; no fitting or test-based tuning."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/final_training/calibrated_lead_time_test_predictions.csv"
OUT = ROOT / "results/uncertainty_evaluation"

def evaluate(g):
    y = g["Actual_7D_Demand"].to_numpy()
    p = g["P50"].to_numpy()
    e = y-p
    r = {"Rows": len(g), "MAE": np.abs(e).mean(),
         "RMSE": np.sqrt(np.mean(e**2)),
         "WAPE_Percent": 100*np.abs(e).sum()/np.abs(y).sum() if np.abs(y).sum() else np.nan,
         "Mean_Error_Actual_Minus_P50": e.mean()}
    for s in ("Original", "Calibrated"):
        l = g["P10_"+s].to_numpy()
        u = g["P90_"+s].to_numpy()
        r.update({s+"_Coverage_Percent":100*np.mean((y>=l)&(y<=u)),
                  s+"_Below_Percent":100*np.mean(y<l),
                  s+"_Above_Percent":100*np.mean(y>u),
                  s+"_Width":np.mean(u-l),
                  s+"_Interval_Score":np.mean(u-l+10*np.maximum(l-y,0)+10*np.maximum(y-u,0))})
    return r

def main():
    d = pd.read_csv(SOURCE, parse_dates=["Forecast_Origin","Target_End_Date"])
    keys = ["Store ID","Product ID","Forecast_Origin"]
    cols = ["Actual_7D_Demand","P50","P10_Original","P90_Original","P10_Calibrated","P90_Calibrated"]
    if d.empty or d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError("Empty data, missing keys or duplicate forecast origins")
    if not np.isfinite(d[cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite predictions")
    if not (d.Target_End_Date-d.Forecast_Origin).eq(pd.Timedelta(days=7)).all():
        raise ValueError("Unexpected forecast horizon")
    for s in ("Original","Calibrated"):
        if ((d["P10_"+s]>d.P50)|(d.P50>d["P90_"+s])).any():
            raise ValueError("Quantile ordering violation: "+s)
    OUT.mkdir(parents=True,exist_ok=True)
    overall = pd.DataFrame([evaluate(d)])
    overall.to_csv(OUT/"overall_metrics.csv",index=False)
    for key,name in [("Store ID","store"),("Product ID","product"),(["Store ID","Product ID"],"store_product")]:
        rows=[]
        for k,g in d.groupby(key):
            names=key if isinstance(key,list) else [key]
            vals=k if isinstance(k,tuple) else (k,)
            rows.append(dict(zip(names,vals)) | evaluate(g))
        pd.DataFrame(rows).to_csv(OUT/f"{name}_metrics.csv",index=False)
    y=d.Actual_7D_Demand.to_numpy()
    rows=[]
    for col,q in [("P10_Original",.1),("P50",.5),("P90_Original",.9),("P10_Calibrated",.1),("P90_Calibrated",.9)]:
        e=y-d[col].to_numpy()
        rows.append({"Prediction":col,"Quantile":q,"Pinball_Loss":np.maximum(q*e,(q-1)*e).mean()})
    pd.DataFrame(rows).to_csv(OUT/"pinball_metrics.csv",index=False)
    daily=pd.DataFrame([{"Forecast_Origin":k}|evaluate(g) for k,g in d.groupby("Forecast_Origin")])
    daily.to_csv(OUT/"daily_metrics.csv",index=False)
    # Fixed calendar phases, not selected for best coverage. Each phase has disjoint targets.
    phase=(d.Forecast_Origin-d.Forecast_Origin.min()).dt.days%7
    pd.DataFrame([{"Phase":k}|evaluate(g) for k,g in d.groupby(phase)]).to_csv(OUT/"nonoverlapping_phase_metrics.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(daily.Forecast_Origin,daily.Original_Coverage_Percent,label="Original")
    ax.plot(daily.Forecast_Origin,daily.Calibrated_Coverage_Percent,label="Calibrated")
    ax.axhline(80,ls="--",color="gray",label="Nominal 80%")
    ax.set(ylabel="Coverage (%)",xlabel="Forecast origin",ylim=(0,100))
    ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(OUT/"coverage_over_time.png",dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(y-d.P50.to_numpy(),bins=50)
    ax.axvline(0,color="gray",ls="--")
    ax.set(xlabel="Actual minus P50 (units)",ylabel="Count")
    fig.tight_layout(); fig.savefig(OUT/"forecast_errors.png",dpi=200); plt.close(fig)
    print(overall.T.to_string(header=False))
    print("Saved:",OUT)
    print("Evaluation only: alternative calibration requires validation predictions.")

if __name__ == "__main__":
    main()
