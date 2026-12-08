from pathlib import Path
import streamlit as st
st.set_page_config(page_title='Corporate Credit Review | Team 1',layout='wide',initial_sidebar_state='collapsed')
from src.data_loader import load,model_label
from src.policy_adapter import run_policy,POLICY_STATUS
from src.scenario_state import init,reset,navigate,scenario,scenario_controls
from views import review_workspace,company_intelligence,strategy_lab
ROOT=Path(__file__).resolve().parent
st.markdown('<style>'+ (ROOT/'assets/styles.css').read_text()+'</style>',unsafe_allow_html=True)
init()
try:
    models,residuals,locks,metrics,_=load()
except Exception as e:
    st.error(f'Data validation failed: {e}'); st.stop()
@st.cache_data(show_spinner=False,max_entries=48)
def cached_policy(frame,residuals,s): return run_policy(frame,residuals,s)
with st.container(key='nav_rail'):
    for page,short,icon in [('Review Workspace','Review',':material/dashboard:'),('Company Intelligence','Company',':material/apartment:'),('Strategy Lab','Strategy',':material/monitoring:')]:
        st.button(short,key='nav_'+short,icon=icon,help=page,type='primary' if st.session_state.page==page else 'secondary',on_click=navigate,args=(page,),use_container_width=True)
with st.container(key='masthead'):
    a,b,c=st.columns([5,1.65,1.05],vertical_alignment='center')
    a.markdown('<div class="hero"><div class="eyebrow">UC BERKELEY / IEOR 242A</div><h1>Machine Learning Team 1</h1><p>Corporate Credit Review Dashboard</p></div>',unsafe_allow_html=True)
    b.toggle('Presentation mode',key='presentation')
    c.button('Reset demo',on_click=reset,use_container_width=True)
if st.session_state.presentation:
    st.markdown('<style>.section-kicker,.footer{display:none}.metric-number{font-size:clamp(26px,3vw,52px)!important}.journey-value{font-size:clamp(22px,2.5vw,42px)!important}</style>',unsafe_allow_html=True)
page=st.session_state.page
st.header({'Review Workspace':'Portfolio Review Allocation','Company Intelligence':'Company-Level Credit Assessment','Strategy Lab':'Model & Policy Evaluation'}[page])
context=st.empty() if page!='Strategy Lab' else None
if page=='Review Workspace':
    kpis=st.container()
    with st.container(key='workspace_row'):
        left,right=st.columns([2.35,1],gap='medium')
        # Read controls first; the left card is filled after the unified calculation.
        with right:
            with st.container(border=True,key='scenario_card'): scenario_controls(models)
        with left: body=st.container(border=True,key='workspace_map_card')
s=scenario(); year=st.session_state.year; key=st.session_state.model
frame=models[key].loc[lambda d:d.target_year==year].copy()
d=cached_policy(frame,residuals[key],s)
if st.session_state.selected_company not in set(d.company_id):
    st.session_state.selected_company=d.iloc[0].company_id
    st.session_state.company_picker=d.iloc[0].company_id
if context is not None: context.caption(f'OUTCOME FY {year}  /  INPUT FY {year-2}–{year-1}  /  {model_label(key)}  ·  {POLICY_STATUS}')
if page=='Review Workspace':
    with kpis:
        st.markdown('<div class="section-spacer-top"></div>',unsafe_allow_html=True)
        review_workspace.kpi_cards(d,s)
        st.markdown('<div class="section-spacer-bottom"></div>',unsafe_allow_html=True)
    with body: review_workspace.show(d,s)
elif page=='Company Intelligence': company_intelligence.show(d,s)
else: strategy_lab.show(frame,residuals[key],s,metrics,locks)
if page!='Strategy Lab': st.markdown('<div class="footer">IEOR 242A · MACHINE LEARNING TEAM 1 &nbsp; / &nbsp; Decision support, not a credit rating or bankruptcy prediction.</div>',unsafe_allow_html=True)
