"""Capstone decision support dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
import sklearn

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Uncertainty-Aware Inventory Forecasting | 268506E', page_icon='📦', layout='wide', initial_sidebar_state='expanded')
st.markdown("""<style>
.stApp {background:#f1f5f9; color:#10233e;}
.block-container {max-width:1500px; padding-top:2.5rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#172e4b;}
[data-testid="stSidebar"] * {color:#f1f5f9 !important;}
[data-testid="stMetric"] {background:white; border:1px solid #dce4ee; border-radius:14px; padding:18px; box-shadow:0 2px 8px #10233e08;}
[data-testid="stMetricValue"] {font-weight:650; color:#10233e;}
[data-testid="stDataFrame"] {border-radius:10px; overflow:hidden;}
.stButton button,.stDownloadButton button {border-radius:8px; font-weight:600;}
h1,h2,h3 {letter-spacing:-0.025em;}

/* Native sidebar remains in normal Streamlit layout. */
[data-testid="stHeader"] {background:#10233e !important; color:white !important;}
[data-testid="stHeader"] button {color:white !important;}
[data-testid="stHeader"]::before {
    content:"Uncertainty-Aware Inventory Forecasting";
    display:flex;
    align-items:center;
    white-space:nowrap;
    
    height:100%;
    margin-left:16px;
    color:#f8fafc;
    font-size:16px;
    font-weight:700;
    letter-spacing:.01em;
}
[data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"], [data-testid="stSidebarHeader"] {background-color:#172e4b !important;}
[data-testid="stSidebar"] {border-right:1px solid #28415e;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:8px;}
[data-testid="stSidebar"] button {color:#f1f5f9 !important;}
[data-testid="stSidebar"] .stButton button {width:100%; justify-content:flex-start; border:0; box-shadow:none; background:#172e4b !important; min-height:42px; padding:8px 12px; border-radius:9px; font-weight:500;}
[data-testid="stSidebar"] .stButton button[kind="primary"], [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"], [data-testid="stSidebar"] .stButton button:hover {background:#284e78 !important;}
[data-testid="stSidebar"] .stButton button:focus-visible {outline:2px solid #93c5fd;}
.nav-label {color:#9fb3cd !important; font-size:12px; letter-spacing:.05em; margin:12px 0 4px;}
.brand-top {display:flex; align-items:center; gap:10px; padding:12px 10px; background:#10233e; border-radius:8px; color:white !important;}
.brand-top strong {font-size:16px; font-weight:650; display:block; line-height:1.35;}
.brand-top small {font-size:12px; color:#b4c7e1 !important; display:block;}
.block-container {padding-top:4rem !important;}

/* Permanent desktop navigation: retain native flex layout. */
[data-testid="stSidebar"] {
    width:255px !important;
    min-width:255px !important;
    max-width:255px !important;
    flex:0 0 255px !important;
    margin-left:0 !important;
   
    transform:none !important;
    visibility:visible !important;
    position:sticky !important;
 
    height:100dvh !important;
}
[data-testid="stSidebarContent"] {
    width:100% !important;
    height:100% !important;
    overflow-y:auto !important;
    overflow-x:hidden !important;
    visibility:visible !important;
}
[data-testid="stSidebarUserContent"] {visibility:visible !important;}
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebar"] button[aria-label="Close sidebar"],
button[aria-label="Open sidebar"] {display:none !important;}
[data-testid="stSidebar"] .stButton,
[data-testid="stSidebar"] .stButton > div,
[data-testid="stSidebar"] .stButton button {width:100% !important;}
[data-testid="stSidebar"] .stButton button {
    display:flex !important;
    justify-content:flex-start !important;
    align-items:center !important;
    text-align:left !important;
    direction:ltr !important;
}
[data-testid="stSidebar"] .stButton button p,
[data-testid="stSidebar"] .stButton button span,
[data-testid="stSidebar"] .stButton button div {
    width:100% !important;
    margin-left:0 !important;
    margin-right:auto !important;
    text-align:left !important;
    justify-content:flex-start !important;
}
[data-testid="stSidebar"] .stButton button p {
    font-weight:700 !important;
    letter-spacing:.01em;
}
[data-testid="stSidebar"] .stButton button p::first-letter {
    font-weight:900 !important;
    font-size:1.12em;
    text-shadow:.35px 0 currentColor;
    margin-right:8px;
}
</style>""", unsafe_allow_html=True)

def chart(fig, y=None, x=None):
    fig.update_layout(template='plotly_white', height=370, margin=dict(l=25,r=25,t=35,b=30), paper_bgcolor='white', plot_bgcolor='white', font=dict(color='#10233e'), legend=dict(orientation='h', y=1.12), hoverlabel=dict(bgcolor='white'))
    if y: fig.update_yaxes(title=y)
    if x: fig.update_xaxes(title=x)
    st.plotly_chart(fig,use_container_width=True)

def bars(df, category, metric, label, best=None):
    colors=['#0d9488' if v==best else '#7897bb' for v in df[category]]
    fig=go.Figure(go.Bar(x=df[category].str.replace('_',' '),y=df[metric],marker_color=colors,text=df[metric].map(lambda v:f'{v:,.2f}'),textposition='outside',cliponaxis=False))
    fig.update_yaxes(range=[0,max(df[metric])*1.2] if max(df[metric])>0 else [0,1])
    chart(fig,label)

def table(df):
    st.dataframe(df,use_container_width=True,hide_index=True)


@st.cache_data
def read_csv(relative):
    return pd.read_csv(ROOT / relative)

def load(relative):
    try:
        return read_csv(relative)
    except (OSError, ValueError) as exc:
        st.error(f'Cannot read {relative}: {exc}. Run the corresponding project script first.')
        st.stop()

def download(df, name):
    st.download_button('⬇ Download CSV', df.to_csv(index=False).encode(), name, 'text/csv', key=name)

def pair(df, key):
    a,b=st.columns(2)
    store = a.selectbox('Store', sorted(df['Store ID'].unique()), key=key+'s')
    subset = df[df['Store ID']==store]
    product = b.selectbox('Product', sorted(subset['Product ID'].unique()), key=key+'p')
    return subset[subset['Product ID']==product].copy()

def recommendation(p50, upper, multiplier, on_hand, outstanding):
    safety = multiplier * max(0., upper-p50)
    target = p50+safety
    position = on_hand+outstanding
    return safety, target, position, max(0, math.ceil(target-position))

@st.cache_resource
def models():
    meta = json.loads((ROOT/'models/calibration_parameters.json').read_text())
    if meta['sklearn_version'] != sklearn.__version__:
        raise ValueError(f"Model requires scikit-learn {meta['sklearn_version']}; installed {sklearn.__version__}")
    return meta, [joblib.load(ROOT/f'models/quantile_p{q}.joblib') for q in (10,50,90)]

def live_features(history, origin, seasonality):
    h = history.copy(); h['Date']=pd.to_datetime(h.Date)
    h=h[h.Date<origin].sort_values('Date').tail(28)
    expected=pd.date_range(origin-pd.Timedelta(days=28), periods=28)
    if len(h)!=28 or not np.array_equal(h.Date.to_numpy(),expected.to_numpy()):
        raise ValueError('Need 28 consecutive historical days before the forecast origin.')
    d=h.Demand.to_numpy(dtype=float)
    if not np.isfinite(d).all() or (d<0).any(): raise ValueError('Invalid historical demand')
    row={k:h.iloc[-1][k] for k in ['Store ID','Product ID','Category','Region']}
    row['Seasonality']=seasonality
    angle=2*np.pi*origin.dayofyear/365.25
    row.update(day_of_week=origin.dayofweek,month=origin.month,day_sin=np.sin(angle),day_cos=np.cos(angle))
    row.update({f'demand_lag_{i}':d[-i] for i in (1,7,14,28)})
    row.update({f'rolling_mean_{i}':d[-i:].mean() for i in (7,28)})
    return pd.DataFrame([row])


NAV = [('Overview','▦'),('Demand forecasting','⌁'),('Uncertainty analysis','◇'),('Inventory optimization','⬡'),('Scenario simulator','☷'),('Model evaluation','▥'),('Methodology','▤')]
if 'nav_page' not in st.session_state:
    st.session_state.nav_page = 'Overview'
def navigate(name):
    st.session_state.nav_page = name
with st.sidebar:
    st.markdown("""<div class="brand-top"><svg width="26" height="26" top="5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"><path d="m12 2 5 3v6l-5 3-5-3V5z M7 10l-5 3v6l5 3 5-3v-5 M17 10l5 3v6l-5 3-5-3 M7 5l5 3 5-3 M12 8v6 M2 13l5 3 5-3 M7 16v6 M12 13l5 3 5-3 M17 16v6"/></svg><div><strong>Inventory Intelligence</strong><small>Predict · Optimize · Decide</small></div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
    for name, symbol in NAV:
        st.button(f'{symbol} {name}', key='nav_'+name, type='primary' if st.session_state.nav_page==name else 'secondary', on_click=navigate, args=(name,), use_container_width=True)
    st.divider()
    st.caption('Capstone · 268506E')
    st.caption('Research prototype · Seven-day horizon')
page=st.session_state.nav_page
st.caption('RESEARCH DASHBOARD / '+page.upper())
st.title('Performance overview' if page=='Overview' else page)
st.caption('Uncertainty-aware seven-day demand forecasting and replenishment decision support')
P='results/final_training/'
U='results/uncertainty_evaluation/'
I='results/advanced_inventory/'
S='results/scenario_analysis/'
if page=='Overview':
    m=load(P+'model_comparison.csv'); u=load(U+'overall_metrics.csv').iloc[0]; inv=load(I+'policy_comparison.csv'); b=load(S+'buffer_comparison.csv')
    best=b.loc[b.Illustrative_Cost.idxmin()]; ua=inv[inv.Policy=='Uncertainty_Aware'].iloc[0]
    a,c,d,e=st.columns(4)
    a.metric('P50 WAPE',f'{u.WAPE_Percent:.2f}%'); c.metric('Calibrated coverage',f'{u.Calibrated_Coverage_Percent:.2f}%'); d.metric('Uncertainty-aware fill',f'{ua.Fill_Rate_Percent:.2f}%'); e.metric('Lowest default cost',f'{best.Illustrative_Cost:,.0f}')
    st.info(f'Lowest-cost tested configuration: {best.Policy}. Costs are illustrative; coverage target is 80%.')
    left,right=st.columns(2)
    with left:
        st.subheader('Forecast accuracy'); st.caption('WAPE (%) · Lower is better'); bars(m,'Model','WAPE_Percent','WAPE (%)','Quantile P50')
    with right:
        st.subheader('Inventory availability'); st.caption('Fill rate (%) · Higher is better'); bars(inv,'Policy','Fill_Rate_Percent','Fill rate (%)','Uncertainty_Aware')
elif page=='Demand forecasting':
    mode=st.radio('Forecast mode',['Historical test forecasts','Generate forecast from saved models'],horizontal=True)
    if mode.startswith('Historical'):
        df=pair(load(P+'calibrated_lead_time_test_predictions.csv'),'forecast').sort_values('Forecast_Origin')
        fig=go.Figure()
        fig.add_scatter(x=df.Forecast_Origin,y=df.P10_Calibrated,line=dict(width=0),name='Lower bound',showlegend=False)
        fig.add_scatter(x=df.Forecast_Origin,y=df.P90_Calibrated,fill='tonexty',fillcolor='rgba(37,99,235,0.17)',line=dict(width=0),name='Calibrated interval')
        for col,color,label in [('Actual_7D_Demand','#10233e','Actual demand'),('P50','#0d9488','Median forecast')]: fig.add_scatter(x=df.Forecast_Origin,y=df[col],name=label,line=dict(color=color,width=2))
        chart(fig,'Seven-day demand (units)','Forecast origin')
        table(df); download(df,'selected_forecasts.csv')
    else:
        raw=load('data/raw/sales_data.csv'); hist=pair(raw,'live'); origin=pd.Timestamp(st.date_input('Forecast origin',pd.to_datetime(hist.Date).max().date()))
        season=st.selectbox('Known seasonality at forecast origin',sorted(raw.Seasonality.unique()))
        st.caption('Uses demand strictly before origin; forecasts days t+1 to t+7. Category and region are assumed unchanged from latest history. Select seasonality known at decision time.')
        if st.button('Generate seven-day forecast'):
            try:
                meta, fitted=models(); x=live_features(hist,origin,season)[meta['features']]
                lo,mid,hi=np.maximum(0,np.sort([float(m.predict(x)[0]) for m in fitted])); adj=meta['calibration_adjustment']
                result=pd.DataFrame([{'Forecast_Origin':origin.date(),'Target_End_Date':(origin+pd.Timedelta(days=7)).date(),'Store ID':x.iloc[0]['Store ID'],'Product ID':x.iloc[0]['Product ID'],'P10_Original':lo,'P50':mid,'P90_Original':hi,'P10_Calibrated':max(0,lo-adj),'P90_Calibrated':hi+adj}]); st.session_state['live_result']=result; st.session_state['live_inputs']=(hist.iloc[0]['Store ID'],hist.iloc[0]['Product ID'],origin,season)
            except Exception as exc: st.error(str(exc)); st.session_state.pop('live_result',None)
        if 'live_result' in st.session_state and st.session_state.get('live_inputs')==(hist.iloc[0]['Store ID'],hist.iloc[0]['Product ID'],origin,season):
            result=st.session_state['live_result']; st.caption('Generated forecast · '+str(origin.date())); r=result.iloc[0]; a,b,c=st.columns(3); a.metric('Calibrated lower',f'{r.P10_Calibrated:,.1f}'); b.metric('Median demand',f'{r.P50:,.1f}'); c.metric('Calibrated upper',f'{r.P90_Calibrated:,.1f}'); table(result); download(result,'generated_forecast.csv')
elif page=='Uncertainty analysis':
    u=load(U+'overall_metrics.csv').iloc[0]; a,b,c=st.columns(3)
    a.metric('Original coverage',f'{u.Original_Coverage_Percent:.2f}%'); b.metric('Calibrated coverage',f'{u.Calibrated_Coverage_Percent:.2f}%'); c.metric('Nominal target','80%')
    d=load(U+'daily_metrics.csv').set_index('Forecast_Origin'); d['Nominal target']=80
    fig=go.Figure();
    for col,color,label in [('Original_Coverage_Percent','#7897bb','Original'),('Calibrated_Coverage_Percent','#0d9488','Calibrated'),('Nominal target','#d97706','Nominal target')]: fig.add_scatter(x=d.index,y=d[col],name=label,line=dict(color=color,dash='dash' if col=='Nominal target' else 'solid'))
    chart(fig,'Coverage (%)','Forecast origin'); st.warning('Observed coverage is below nominal; future coverage is not guaranteed.')
    for name in ['store_metrics.csv','product_metrics.csv','pinball_metrics.csv']:
        st.subheader(name.replace('_',' ').replace('.csv','').title()); table(load(U+name))
elif page=='Inventory optimization':
    inv=load(I+'policy_comparison.csv'); left,right=st.columns(2)
    with left: bars(inv,'Policy','Fill_Rate_Percent','Fill rate (%)','Uncertainty_Aware')
    with right: bars(inv,'Policy','Stockout_Rate_Percent','Stockout rate (%)','Uncertainty_Aware')
    table(inv); download(inv,'inventory_policy_comparison.csv')
    st.subheader('Historical forecast-based order calculator')
    df=pair(load(P+'calibrated_lead_time_test_predictions.csv'),'order'); origin=st.selectbox('Forecast origin',sorted(df.Forecast_Origin.unique(),reverse=True)); r=df[df.Forecast_Origin==origin].iloc[0]
    a,b,c=st.columns(3); on=a.number_input('On-hand units',min_value=0,value=0); outstanding=b.number_input('Outstanding units',min_value=0,value=0); mult=c.slider('Buffer multiplier',0.,1.5,.75,.25)
    safety,target,pos,qty=recommendation(r.P50,r.P90_Calibrated,mult,on,outstanding)
    for col,label,value in zip(st.columns(4),['Safety stock','Order-up-to target','Inventory position','Recommended order'],[safety,target,pos,qty]): col.metric(label,f'{value:,.1f}')
    st.caption('Daily review, arrival before demand on t+7; lost sales. Assumes outstanding orders arrive as scheduled. Not a live purchase order.')
    download(pd.DataFrame([{'Store ID':r['Store ID'],'Product ID':r['Product ID'],'Forecast_Origin':origin,'Buffer':mult,'Safety_Stock':safety,'Target':target,'Inventory_Position':pos,'Order_Quantity':qty}]),'order_recommendation.csv')
    st.subheader('Saved final simulation recommendations'); table(load(I+'last_review_recommendations.csv'))
elif page=='Scenario simulator':
    df=load(S+'buffer_comparison.csv').copy(); a,b,c=st.columns(3)
    h=a.number_input('Holding weight',min_value=0.,value=1.); s=b.number_input('Shortage weight',min_value=0.,value=20.); t=c.slider('Minimum fill rate (%)',0.,100.,95.,.5)
    df['Scenario_Cost']=h*df.Holding_Exposure_Unit_Days+s*df.Unfulfilled
    feasible=df[df.Fill_Rate_Percent>=t].sort_values(['Scenario_Cost','Policy']); df['Feasible']=df.Fill_Rate_Percent>=t
    if feasible.empty: st.warning('No tested policy meets this target.')
    else:
        r=feasible.iloc[0]; st.success(f"Lowest-cost feasible tested policy: {r.Policy} | Fill rate {r.Fill_Rate_Percent:.2f}% | Cost {r.Scenario_Cost:,.2f}")
    fig=go.Figure()
    for flag,color,label in [(False,'#94a3b8','Below target'),(True,'#0d9488','Feasible')]:
        z=df[df.Feasible==flag]; fig.add_scatter(x=z.Scenario_Cost,y=z.Fill_Rate_Percent,text=z.Policy,mode='markers+text',textposition='top center',name=label,marker=dict(size=12,color=color))
    fig.add_hline(y=t,line_dash='dash',line_color='#d97706'); chart(fig,'Fill rate (%)','Illustrative cost')
    table(df); download(df,'custom_scenario.csv'); st.caption('Retrospective comparison of fixed simulated policies, not a new simulation or guaranteed future service level.')
elif page=='Model evaluation':
    df=load(P+'model_comparison.csv'); table(df); metric=st.selectbox('Metric',['MAE','RMSE','WAPE_Percent']); bars(df,'Model',metric,'WAPE (%)' if metric=='WAPE_Percent' else metric+' (units)',df.loc[df[metric].idxmin(),'Model']); download(df,'model_evaluation.csv'); table(load(P+'calibration_comparison.csv'))
elif page == 'Methodology':
    st.subheader('System architecture')
    st.caption('End-to-end uncertainty-aware demand forecasting and inventory replenishment architecture.')
    architecture_path = ROOT / 'assets' / 'system_architecture_original.png'
    if architecture_path.exists():
        left, center, right = st.columns([1, 8, 1])
        with center:
            st.image(str(architecture_path), use_container_width=True)
            st.download_button(
                label='⬇ Download System Architecture',
                data=architecture_path.read_bytes(),
                file_name='system_architecture.png',
                mime='image/png',
                key='architecture_download'
            )
    else:
        st.warning('System architecture image not found. Place it in assets/system_architecture_original.png.')

    st.divider()
    st.subheader('Research methodology')
    st.markdown('**Pipeline:** Historical data → lag and rolling features → chronological training/validation/test → quantile models → validation calibration → inventory simulation → scenario selection.')
    st.subheader('Simulation assumptions')
    table(load(I + 'assumptions.csv'))
    st.subheader('Scenario analysis assumptions')
    table(load(S + 'scenario_assumptions.csv'))
    st.subheader('Research limitations')
    st.warning("""
    - Overlapping forecast windows and temporal shifts.
    - Calibrated coverage remains below the nominal 80% target.
    - Assumed supplier timing and illustrative costs.
    - Lost-sales inventory model.
    - No capacity or minimum-order constraints.
    - Policy selection is retrospective and not independently validated.
    - Only trusted local model artifacts should be loaded.
    """)
