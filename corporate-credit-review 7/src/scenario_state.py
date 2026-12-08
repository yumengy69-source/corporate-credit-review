import streamlit as st
from .decision_engine import Scenario, capacity
from .data_loader import MAIN
from .ui_helpers import compact_model_option
DEFAULTS={'page':'Review Workspace','year':2018,'model':MAIN,'capacity_pct':10,'cost':150,'value':50,'cap':10,'lam':1.0,'w0':25,'w1':25,'w2':25,'w3':25,'selected_company':None,'presentation':False,'search':'','status_filter':'All Companies','map_epoch':0,'research_mode':'Prediction','eval_year':'all','eval_subset':'all firms','eval_err':'mae_pp','eval_features':'Both','eval_treatment':'Both','all_models':False,'heat1':'net','heat2':'selected','decision_mode':'Compare Policies','decision_metric':'Capped deterioration capture rate'}
PARAMS=['year','model','capacity_pct','cost','value','cap','lam','w0','w1','w2','w3']

def init():
    for k,v in DEFAULTS.items():
        # Reassign durable values so Streamlit does not discard a hidden widget's state.
        st.session_state[k]=st.session_state.get(k,v)

def reset():
    epoch=st.session_state.get('map_epoch',0)+1
    for k,v in DEFAULTS.items(): st.session_state[k]=v
    for k in list(st.session_state):
        if k.startswith('_scenario_') or k in ('company_picker','list_picker','weight_warning'): del st.session_state[k]
    st.session_state.map_epoch=epoch

def navigate(page,company=None):
    if st.session_state.page=='Review Workspace' and page!='Review Workspace': st.session_state.map_epoch+=1
    st.session_state.page=page
    if company is not None: select_company(company)

def select_company(company):
    st.session_state.selected_company=company
    st.session_state.company_picker=company

def pick_company():
    st.session_state.selected_company=st.session_state.company_picker

def set_research(mode): st.session_state.research_mode=mode

def scenario():
    a=st.session_state
    return Scenario(a.capacity_pct,a.cost,a.value,a.cap,a.lam,tuple(a[f'w{i}'] for i in range(4)))

def _commit(k):
    a=st.session_state; a[k]=a['_scenario_'+k]
    if k.startswith('w') and not sum(a[f'w{i}'] for i in range(4)):
        for i in range(4): a[f'w{i}']=a[f'_scenario_w{i}']=25
        a.weight_warning=True

def _control(widget,label,k,*args,**kwargs):
    wk='_scenario_'+k
    st.session_state[wk]=st.session_state[k]
    return widget(label,*args,key=wk,on_change=_commit,args=(k,),**kwargs)

def scenario_controls(models):
    st.markdown('<div class="eyebrow">LIVE DECISION PARAMETERS</div>',unsafe_allow_html=True)
    st.subheader('Scenario Lab')
    _control(st.selectbox,'Outcome year','year',[2018,2017,2016])
    _control(st.selectbox,'Forecast model','model',list(models),format_func=compact_model_option)
    _control(st.slider,'Review capacity (%)','capacity_pct',0,100,step=1)
    _control(st.slider,'Review cost ($ / firm)','cost',0,600,step=25)
    _control(st.slider,'Value per point ($)','value',5,150,step=5)
    n=int((models[st.session_state.model].target_year==st.session_state.year).sum())
    st.caption(f'{capacity(n,st.session_state.capacity_pct):,} slots / {n:,} firms · hypothetical values')
    # Keep advanced controls accessible even in presentation mode.
    with st.expander('Advanced Risk Settings'):
        _control(st.slider,'Deterioration cap (pp)','cap',0,30,step=1)
        _control(st.slider,'Lambda (λ)','lam',0.0,3.0,step=.25)
        for i,name in enumerate(['Leverage','Liquidity','Current profitability','Accumulated profitability']):
            _control(st.slider,name,f'w{i}',0,100)
        if st.session_state.pop('weight_warning',False): st.warning('All-zero weights are invalid; equal weights restored.')
        total=sum(st.session_state[f'w{i}'] for i in range(4))
        st.caption('Normalized: '+' / '.join(f'{st.session_state[f"w{i}"]/total:.1%}' for i in range(4)))
