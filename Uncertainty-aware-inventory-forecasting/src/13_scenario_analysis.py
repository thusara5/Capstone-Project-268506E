"""Retrospective cost and buffer sensitivity; uses script 12's fixed horizon."""
from pathlib import Path
import argparse
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
from decision_utils import evaluate_scenarios

BUFFERS=[0,.25,.5,.75,1,1.25,1.5]
HOLDING=[.5,1,2,5]
SHORTAGE=[1,5,10,20,50,100]
TARGETS=[90,95,97,99]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('inventory12',Path(__file__).with_name('12_advanced_inventory_optimization.py'))
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    raw,pred=mod.load_inputs(args.root)
    base=mod.simulate(raw,pred)
    frames=[mod.summarize(base).query("Policy == 'Traditional'").assign(Buffer_Multiplier=np.nan)]
    for b in BUFFERS:
        if b==0: d=base[base.Policy=='Point_P50'].copy()
        elif b==1: d=base[base.Policy=='Uncertainty_Aware'].copy()
        else:
            p=pred.copy(); p['P90_Calibrated']=p.P50+b*(p.P90_Calibrated-p.P50)
            d=mod.simulate(raw,p); d=d[d.Policy=='Uncertainty_Aware'].copy()
        d['Policy']=f'Buffer_{b:.2f}'
        frames.append(mod.summarize(d).assign(Buffer_Multiplier=b))
    summary=pd.concat(frames,ignore_index=True)
    assert summary.Demand.nunique()==1 and summary.Item_Days.nunique()==1
    assert np.allclose(summary.Demand,summary.Fulfilled+summary.Unfulfilled)
    scenarios=[]; choices=[]
    for h in HOLDING:
        for s in SHORTAGE:
            x=summary.copy(); x['Holding_Weight']=h; x['Shortage_Weight']=s
            x['Illustrative_Cost']=h*x.Holding_Exposure_Unit_Days+s*x.Unfulfilled
            scenarios.append(x)
            for target in [0]+TARGETS:
                _, eligible = evaluate_scenarios(x, h, s, target)
                row={'Holding_Weight':h,'Shortage_Weight':s,'Target_Fill_Rate':target,'Feasible':not eligible.empty}
                if not eligible.empty: row.update(eligible.iloc[0][['Policy','Buffer_Multiplier','Fill_Rate_Percent','Average_On_Hand','Illustrative_Cost']].to_dict())
                choices.append(row)
    scenarios=pd.concat(scenarios,ignore_index=True); choices=pd.DataFrame(choices)
    ref=scenarios[(scenarios.Holding_Weight==1)&(scenarios.Shortage_Weight==20)].copy()
    ref['Pareto_Efficient']=[not ((ref.Illustrative_Cost<=r.Illustrative_Cost)&(ref.Fill_Rate_Percent>=r.Fill_Rate_Percent)&((ref.Illustrative_Cost<r.Illustrative_Cost)|(ref.Fill_Rate_Percent>r.Fill_Rate_Percent))).any() for r in ref.itertuples()]
    out=args.root/'results/scenario_analysis'; out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(out/'buffer_comparison.csv',index=False)
    scenarios.to_csv(out/'cost_sensitivity.csv',index=False)
    choices.to_csv(out/'optimal_policy_selection.csv',index=False)
    ref.to_csv(out/'pareto_tradeoff.csv',index=False)
    pd.DataFrame([{'Protection_Days':7,'Intervening_Lead_Days':6,'Evaluation':'Retrospective held-out period; selection not independently validated','Costs':'Illustrative weights; not currency','Buffer':'Multiplier of calibrated upper minus median; not a guaranteed service level'}]).to_csv(out/'scenario_assumptions.csv',index=False)
    b=ref.dropna(subset=['Buffer_Multiplier']).sort_values('Buffer_Multiplier')
    for metric in ['Fill_Rate_Percent','Average_On_Hand','Illustrative_Cost']:
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(b.Buffer_Multiplier,b[metric],marker='o'); ax.set(xlabel='Uncertainty buffer multiplier',ylabel=metric.replace('_',' ')); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); ax.scatter(ref.Illustrative_Cost,ref.Fill_Rate_Percent)
    for r in ref.itertuples(): ax.annotate(r.Policy,(r.Illustrative_Cost,r.Fill_Rate_Percent),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Illustrative cost (holding=1, shortage=20)',ylabel='Fill rate (%)'); fig.tight_layout(); fig.savefig(out/'cost_service_tradeoff.png',dpi=180); plt.close(fig)
    print(ref[['Policy','Fill_Rate_Percent','Average_On_Hand','Illustrative_Cost','Pareto_Efficient']].to_string(index=False)); print('Saved:',out)

if __name__=='__main__': main()
