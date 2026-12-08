import streamlit as st
from src.charts import decision_map,CHART_CONFIG
from src.decision_engine import summary,SELECTED,ELIGIBLE,INELIGIBLE
from src.data_loader import PRED
from src.scenario_state import navigate
from src.ui_helpers import portfolio_insight

def metric(title,value,caption='',kind=''):
    from html import escape
    st.markdown(f'<div class="kpi {kind}"><div class="eyebrow">{escape(title)}</div><div class="metric-number">{escape(str(value))}</div><div class="kpi-note">{escape(caption)}</div></div>',unsafe_allow_html=True)

def kpi_cards(d,s):
    t=summary(d,s)
    util=t['selected']/t['capacity'] if t['capacity'] else 0
    st.markdown(f'''<div class="portfolio-grid">
      <div class="kpi dark hero-kpi"><div class="eyebrow">OPTIMIZATION OBJECTIVE</div><div class="kpi-label">Expected net review value</div><div class="metric-number">${t['net']:,.0f}</div><div class="kpi-note">Hypothetical screening value · selected portfolio</div></div>
      <div class="kpi green allocation-kpi"><div class="eyebrow">RESOURCE ALLOCATION</div><div class="kpi-label">Selected companies</div><div class="metric-number">{t['selected']:,}<small> / {t['capacity']:,}</small></div><div class="capacity-track"><span style="width:{100*util:.2f}%"></span></div><div class="kpi-note">{100*util:.0f}% utilized · {t['unused']:,} unused slots</div></div>
      <div class="kpi mini portfolio-kpi"><div class="eyebrow">PORTFOLIO SIZE</div><div class="metric-number">{t['portfolio']:,}</div><div class="kpi-note">{t['eligible']:,} eligible firms</div></div>
      <div class="kpi mini yellow cost-kpi"><div class="eyebrow">TOTAL REVIEW COST</div><div class="metric-number">${t['cost']:,.0f}</div><div class="kpi-note">${s.cost:,.0f} / firm · hypothetical</div></div>
    </div>''',unsafe_allow_html=True)

def show(d,s):
    t=summary(d,s)
    map_tab,list_tab=st.tabs(['Decision Map','Ranked Review List'])
    with map_tab:
        st.subheader('Interactive Decision Map')
        st.caption(f'Break-even priority: {s.cost/s.value:.2f} points · Hover or select a company to inspect.')
        event=st.plotly_chart(decision_map(d,s,presentation=st.session_state.presentation),use_container_width=True,key=f'map_{st.session_state.map_epoch}_{st.session_state.year}_{st.session_state.model}_{s}',on_select='rerun',selection_mode='points',config=CHART_CONFIG)
        points=event.selection.points if event else []
        selected=[p['customdata'][0] for p in points if p.get('customdata') and p['customdata'][0] in set(d.company_id)]
        if selected:
            navigate('Company Intelligence',selected[-1])
            st.rerun()
        parts=[(t['selected'],'Selected','selected'),(t['eligible']-t['selected'],'Eligible, unreviewed','eligible'),(t['portfolio']-t['eligible'],'Not eligible','ineligible')]
        segments=''.join(f'<span class="{css}" style="width:{100*n/t["portfolio"]:.6f}%"></span>' for n,_,css in parts)
        legend=''.join(f'<span><i class="{css}"></i>{label} <b>{n:,}</b></span>' for n,label,css in parts)
        st.markdown(f'<div class="insight"><div class="eyebrow">ALLOCATION INSIGHT</div><p>{portfolio_insight(t)}</p><div class="segments">{segments}</div><div class="segments-legend">{legend}</div></div>',unsafe_allow_html=True)
    with list_tab:
        st.subheader('Ranked Review List')
        a,b,c=st.columns([1,1,1]); search=a.text_input('Search Company ID',key='search'); status=b.selectbox('Review status',['All Companies',SELECTED,ELIGIBLE,INELIGIBLE],key='status_filter')
        columns=['rank','company_id','feature_year','target_year',PRED,'expected_deterioration','F','priority','net_value','status']
        c.download_button('Export selected firms CSV',d.loc[d.selected,columns].to_csv(index=False).encode(),file_name=f'review_list_{st.session_state.year}.csv',mime='text/csv')
        g=d[d.company_id.str.contains(search,case=False,regex=False)]
        if status!='All Companies': g=g[g.status==status]
        labels=['Rank','Company ID','Feature year','Target year','Forecast (pp)','E[D] (pp)','Vulnerability','Priority','Net value ($)','Review status']
        table=g[columns].set_axis(labels,axis=1).drop(columns=['Feature year','Target year'])
        st.caption(f'{len(g):,} matching companies · select a row to inspect')
        event=st.dataframe(table,hide_index=True,use_container_width=True,height=400,column_config={x:st.column_config.NumberColumn(x,format='%.2f') for x in labels[4:9]},on_select='rerun',selection_mode='single-row',key=f'list_{st.session_state.year}_{st.session_state.model}_{s}_{status}_{search}')
        rows=event.selection.rows if event else []
        if rows and 0<=rows[0]<len(g):
            chosen=g.iloc[rows[0]].company_id
            st.button(f'Inspect {chosen} →',on_click=navigate,args=('Company Intelligence',chosen),key='list_inspect',type='primary')
        if len(g):
            a,b=st.columns([2,1]); chosen=a.selectbox('Company to inspect',g.company_id.tolist(),key='list_picker'); b.button('Open company profile →',on_click=navigate,args=('Company Intelligence',chosen))
        else: st.caption('No companies match the filters.')
