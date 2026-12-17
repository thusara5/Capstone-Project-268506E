"""Daily review, lost-sales simulation using script 10 forecasts.
Origin t: review after demand on t; order arrives before demand on t+L+1
(L complete intervening days). Protection period L+1 = 7 by default.
All policies share initial stock, dates, lead time and cost assumptions.
"""
from pathlib import Path
import argparse
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
from decision_utils import recommendation

KEYS = ['Store ID', 'Product ID']
POLICIES = ['Traditional', 'Point_P50', 'Uncertainty_Aware']


def load_inputs(root):
    raw = pd.read_csv(root/'data/raw/sales_data.csv', parse_dates=['Date']).sort_values(KEYS+['Date'])
    pred = pd.read_csv(root/'results/final_training/calibrated_lead_time_test_predictions.csv', parse_dates=['Forecast_Origin','Target_End_Date'])
    for frame, date, cols in [(raw,'Date',['Demand','Inventory Level']), (pred,'Forecast_Origin',['Actual_7D_Demand','P50','P90_Calibrated'])]:
        if frame[KEYS+[date]+cols].isna().any().any() or frame.duplicated(KEYS+[date]).any():
            raise ValueError('Missing data or duplicate keys')
        if not np.isfinite(frame[cols]).all().all() or (frame[cols]<0).any().any():
            raise ValueError('Invalid numeric inputs')
        if not frame.sort_values(KEYS+[date]).groupby(KEYS)[date].diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError('Non-contiguous dates')
    if not (pred.Target_End_Date-pred.Forecast_Origin).eq(pd.Timedelta(days=7)).all():
        raise ValueError('Expected seven-day forecasts')
    if (pred.P90_Calibrated<pred.P50).any():
        raise ValueError('Invalid upper bound')
    g=raw.groupby(KEYS)['Demand']
    raw['Traditional_Target']=7*g.transform(lambda s:s.shift(1).rolling(28).mean())
    raw['Check_Target']=g.transform(lambda s:s.shift(-1).rolling(7).sum().shift(-6))
    pred=pred.merge(raw[KEYS+['Date','Traditional_Target','Check_Target','Inventory Level']],left_on=KEYS+['Forecast_Origin'],right_on=KEYS+['Date'],how='left',validate='one_to_one')
    if pred[['Traditional_Target','Check_Target','Inventory Level']].isna().any().any() or not np.allclose(pred.Check_Target,pred.Actual_7D_Demand):
        raise ValueError('Forecast targets do not match raw data')
    return raw,pred


def simulate(raw,pred,holding=1.,shortage=20.,lead=6):
    if lead!=6: raise ValueError('Seven-day protection period requires six intervening days; other horizons require separate modelling or explicit approximation')
    if not all(math.isfinite(x) and x>=0 for x in (holding,shortage)): raise ValueError('Invalid costs')
    rows=[]
    rawgroups={k:g.set_index('Date') for k,g in raw.groupby(KEYS)}
    for key,group in pred.groupby(KEYS):
        group=group.sort_values('Forecast_Origin').set_index('Forecast_Origin')
        hist=rawgroups[key]
        first,last=group.index.min(),group.index.max()
        # Start after first origin. Stop at last origin+1: all evaluated demand days
        # have a preceding review; do not append a no-review terminal tail.
        initial=float(group.iloc[0]['Inventory Level'])
        for policy in POLICIES:
            stock=initial; pipeline=defaultdict(float)
            for origin,f in group.iterrows():
                day=origin+pd.Timedelta(days=1)
                median=float(f.P50); upper=float(f.P90_Calibrated)
                target={'Traditional':float(f.Traditional_Target),'Point_P50':median,'Uncertainty_Aware':upper}[policy]
                safety=upper-median if policy=='Uncertainty_Aware' else 0.
                outstanding=sum(pipeline.values()); position=stock+outstanding
                _, _, _, order = recommendation(target, target, 0, stock, outstanding)
                due=origin+pd.Timedelta(days=lead+1)
                if order: pipeline[due]+=order
                opening=stock; received=pipeline.pop(day,0.); available=opening+received
                demand=float(hist.loc[day,'Demand']); sold=min(available,demand); lost=demand-sold; stock=available-sold
                closing_pipeline=sum(pipeline.values())
                if not math.isclose(opening+received,sold+stock,abs_tol=1e-8) or not math.isclose(outstanding+order,received+closing_pipeline,abs_tol=1e-8): raise AssertionError('Inventory conservation failed')
                rows.append(dict(zip(KEYS,key))|{'Policy':policy,'Forecast_Origin':origin,'Demand_Date':day,'Order_Due_Date':due,'Opening_On_Hand':opening,'Outstanding_Before_Order':outstanding,'Inventory_Position':position,'P50':median,'Calibrated_Upper':upper,'Safety_Stock':safety,'Order_Up_To_Target':target,'Order_Quantity':order,'Received':received,'Demand':demand,'Fulfilled':sold,'Unfulfilled':lost,'Closing_On_Hand':stock,'Outstanding_End':closing_pipeline,'Stockout':int(lost>0),'Holding_Cost':holding*stock,'Shortage_Cost':shortage*lost,'Illustrative_Cost':holding*stock+shortage*lost,'Startup':int((day-first).days<=lead)})
    return pd.DataFrame(rows)


def summarize(detail):
    rows=[]
    for policy,g in detail.groupby('Policy',sort=False):
        demand=g.Demand.sum()
        rows.append({'Policy':policy,'Item_Days':len(g),'Demand':demand,'Fulfilled':g.Fulfilled.sum(),'Unfulfilled':g.Unfulfilled.sum(),'Fill_Rate_Percent':100*g.Fulfilled.sum()/demand if demand else np.nan,'Stockout_Item_Days':g.Stockout.sum(),'Stockout_Rate_Percent':100*g.Stockout.mean(),'Average_On_Hand':g.Closing_On_Hand.mean(),'Units_Ordered':g.Order_Quantity.sum(),'Units_Received':g.Received.sum(),'Holding_Exposure_Unit_Days':g.Closing_On_Hand.sum(),'Illustrative_Cost':g.Illustrative_Cost.sum()})
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--holding',type=float,default=1); p.add_argument('--shortage',type=float,default=20); args=p.parse_args()
    raw,pred=load_inputs(args.root); detail=simulate(raw,pred,args.holding,args.shortage)
    out=args.root/'results/advanced_inventory'; out.mkdir(parents=True,exist_ok=True)
    summary=summarize(detail); summary.to_csv(out/'policy_comparison.csv',index=False)
    summarize(detail[detail.Startup==0]).to_csv(out/'post_startup_comparison.csv',index=False)
    detail.to_csv(out/'daily_inventory_details.csv',index=False)
    detail.sort_values('Forecast_Origin').groupby(KEYS+['Policy']).tail(1).to_csv(out/'last_review_recommendations.csv',index=False)
    pd.DataFrame([{'Intervening_Lead_Days':6,'Arrival_Offset_Days':7,'Review_Days':1,'Protection_Days':7,'Holding_Weight':args.holding,'Shortage_Weight':args.shortage,'Initial_Stock_Assumption':'Raw inventory at first origin treated as closing stock; no outstanding orders','Holding_Basis':'Closing stock unit-days','Demand_Model':'Lost sales; no backorders'}]).to_csv(out/'assumptions.csv',index=False)
    for metric in ['Fill_Rate_Percent','Average_On_Hand','Illustrative_Cost']:
        ax=summary.plot.bar(x='Policy',y=metric,legend=False,rot=0,figsize=(9,4)); ax.set_ylabel(metric.replace('_',' ')); ax.figure.tight_layout(); ax.figure.savefig(out/f'{metric}.png',dpi=180); plt.close(ax.figure)
    print(summary.to_string(index=False)); print('Saved:',out)

if __name__=='__main__': main()
