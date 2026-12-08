import streamlit as st
import plotly.graph_objects as go
from src.charts import style,heatmap,CHART_CONFIG
from src.data_loader import GROUP,model_label,MAIN
from src.scenario_state import set_research
from src.ui_helpers import forecast_slice,BASELINE,CLIPPED
from src.historical import table, comparison, metric_values, POLICIES
from html import escape
from src.research_visuals import paired_chart, paired_results, robustness_results

def show(frame,residuals,s,metrics,locks):
    with st.container(key='strategy_v7'):
        if st.session_state.research_mode not in ('Prediction','Decision'):
            st.session_state.research_mode='Prediction'
        with st.container(key='research_cards'):
            for col,(mode,icon,title) in zip(st.columns([1,1],gap='medium'),[('Prediction',':material/insights:','Prediction Performance'),('Decision',':material/account_tree:','Decision Effectiveness')]):
                idx=['Prediction','Decision'].index(mode)+1
                col.button(f'**0{idx} — {title}**',icon=icon,key='research_'+mode,type='primary' if st.session_state.research_mode==mode else 'secondary',on_click=set_research,args=(mode,),use_container_width=True)
        if st.session_state.research_mode=='Prediction': prediction(metrics,locks)
        else: decision()
        with st.container(border=True,key='paired_evidence'):
            st.subheader('Prediction Accuracy vs. Decision Effectiveness')
            rows=paired_results(metrics)
            st.markdown(f'**All test years · Combined Score · {rows[0]["reviews"]:,} matched reviews**')
            st.plotly_chart(paired_chart(metrics),use_container_width=True,config=CHART_CONFIG)
            st.markdown('<div class="research-conclusion">Lower prediction error does not necessarily lead to better review decisions.</div>',unsafe_allow_html=True)
        if not st.session_state.presentation:
            with st.expander('Robustness & Methodology'):
                robustness_summary()
                st.subheader('Detailed sensitivity results')
                historical_sensitivity()
                st.subheader('Methodology & limitations')
                st.markdown("""- Validation residuals: 233 firms in 2015; transfer to later years is assumed.
- Extreme observations are retained; 2,336 of 2,815 test firms are from 2018.
- Historical listed firms are not a representative current lending portfolio. Fiscal-year timing does not establish filing availability.
- Monetary values are hypothetical screening utility, not observed savings or causal review benefits.
- Financial vulnerability is a review preference, not a default probability.""")

def prediction(metrics,locks):
    with st.container(border=True,key='prediction_filters'):
        a,b=st.columns(2,gap='medium')
        subset=a.selectbox('Evaluation sample',['all firms','large declines'],format_func=lambda x:'All firms' if x=='all firms' else 'Actual decline ≥ 10 pp',key='eval_subset')
        err=b.selectbox('Error measure',['mae_pp','median_ae_pp'],format_func=lambda x:'Mean absolute error' if x=='mae_pp' else 'Median absolute error',key='eval_err')
        with st.expander('Advanced Model Comparison'):
            a,b,c=st.columns([1,1.5,1],gap='medium')
            yr=a.selectbox('Evaluation year',['all','2016','2017','2018'],format_func=lambda x:'All test years' if x=='all' else x,key='eval_year')
            features=b.selectbox('Feature set',['Both','current_levels','current_levels_and_changes'],format_func=lambda x:{'Both':'Both feature sets','current_levels':'Current features only','current_levels_and_changes':'Current + historical changes'}[x],key='eval_features')
            treatment=c.selectbox('Training target',['Both','original','clipped'],format_func=lambda x:x.title(),key='eval_treatment')
            all_models=st.checkbox('Show all model configurations',key='all_models')
    g=forecast_slice(metrics,yr,subset,features,treatment,all_models)
    if g.empty: st.info('No configurations match these filters.'); return
    def label(k):
        return {MAIN:'Main Random Forest',BASELINE:'Zero Change Baseline',CLIPPED:'Clipped Random Forest'}.get(k,model_label(k))
    g['Configuration']=[label(k) for k in g[GROUP].itertuples(index=False,name=None)]
    g=g.sort_values([err,'Configuration'],ascending=[False,False]); best=g[err].min(); winners=g.loc[g[err]==best,'Configuration'].tolist()
    measure='MAE' if err=='mae_pp' else 'median AE'
    chart_height=max(310,37*len(g)+80)
    with st.container(key='prediction_results'):
        a,b=st.columns([2.25,1],gap='medium')
        with a:
            with st.container(border=True,key='focused_performance'):
                st.subheader('Focused Model Performance' if not all_models else 'Forecast Model Performance')
                fig=go.Figure(go.Bar(y=g.Configuration,x=g[err],orientation='h',marker_color=['#6d8b78' if x==best else '#d7b47d' if m=='Zero change' else '#cda28c' for x,m in zip(g[err],g.model)],text=[f'{x:.2f}' for x in g[err]],textposition='auto',customdata=g[['n','mae_pp','median_ae_pp']].to_numpy(),hovertemplate='%{y}<br>N: %{customdata[0]}<br>MAE: %{customdata[1]:.2f} pp<br>Median AE: %{customdata[2]:.2f} pp<extra></extra>'))
                fig.update_xaxes(title='Absolute prediction error (pp) · lower is better'); fig.update_layout(showlegend=False)
                st.plotly_chart(style(fig,chart_height),use_container_width=True,config=CHART_CONFIG)
                st.markdown(f'**{int(g.n.iloc[0]):,} firms · {"All test years" if yr=="all" else yr}**')
        with b:
            with st.container(key='finding_panel'):
                st.markdown(f'<div class="kpi dark finding-card compact v7-result" style="--v7-card-min:{chart_height+76}px"><div class="eyebrow">KEY FINDING</div><div class="metric-number">{best:.2f} <small>pp</small></div><div class="kpi-label">Lowest {measure} among displayed models</div><p>{escape(", ".join(winners))}</p></div>',unsafe_allow_html=True)
    if not st.session_state.presentation:
        with st.expander('Exact experiment results and validation settings'):
            data=g.merge(locks,on=GROUP,validate='one_to_one')
            st.dataframe(data[['Configuration','n','mae_pp','median_ae_pp','validation_mae_pp','settings','main_for_policy']],hide_index=True,use_container_width=True)

def decision():
    with st.container(border=True,key='policy_panel'):
        st.subheader('Policy Battle')
        st.markdown('**Historical evaluation · Fixed reference scenario**')
        a,b=st.columns([1,1.2],gap='medium')
        mode=a.radio('Comparison',['Compare Policies','Compare Models'],horizontal=True,key='decision_mode')
        primary=['Capped deterioration capture rate','Realized hypothetical net review utility','No-decline review rate']
        if st.session_state.get('decision_metric') not in primary:
            st.session_state.decision_metric=primary[0]
        measure=b.selectbox('Evaluation metric',primary,key='decision_metric')
        with st.expander('Advanced Decision Comparison'):
            year=st.selectbox('Evaluation year',['All test years',2016,2017,2018],key='policy_year')
            st.markdown('**Reference:** 10% annual capacity · $150 cost · $50/point · λ=1 · cap=10 pp · equal weights · 500 random draws/year')
        models=table('all_models_summary').model.unique().tolist()
        main=' | '.join(MAIN)
        if mode=='Compare Policies':
            model=st.selectbox('Forecast specification',models,index=models.index(main),format_func=lambda x:model_label(tuple(x.split(' | '))),key='policy_model')
            d=comparison(year,mode,model=model)
        else:
            strategy=st.selectbox('Fixed review strategy',list(POLICIES)[:5],format_func=POLICIES.get,key='fixed_policy')
            d=comparison(year,mode,strategy=strategy)
            model=main
        if d.empty: st.info('No matching historical records.'); return
        values,unit,lower=metric_values(d,measure); d=d.assign(display_value=values).sort_values('display_value',ascending=not lower)
        best=d.display_value.min() if lower else d.display_value.max()
        matched=d.review_count.nunique()==1
        if matched: st.markdown(f'**{int(d.review_count.iloc[0]):,} matched reviews · {year}**')
        else: st.warning('Review counts differ; compare with caution.')
        def fmt(v): return f'${v:,.0f}' if unit=='$' else f'{v:,.2f}{"%" if unit=="%" else " pp"}'
        chart_height=max(310,38*len(d)+80)
        a,b=st.columns([2.25,1],gap='medium')
        with a:
            fig=go.Figure(go.Bar(x=d.display_value,y=d.label,orientation='h',marker_color=['#668677' if v==best else '#d1b295' for v in d.display_value],text=[fmt(v) for v in d.display_value],textposition='auto',customdata=d[['review_count','capture_rate']].to_numpy(),hovertemplate='%{y}<br>Reviews: %{customdata[0]}<br>Capture rate: %{customdata[1]:.2%}<extra></extra>'))
            fig.update_xaxes(title=measure); fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig,chart_height),use_container_width=True,config=CHART_CONFIG)
        with b:
            winners=', '.join(d.loc[d.display_value==best,'label'])
            st.markdown(f'<div class="kpi dark finding-card compact v7-result" style="--v7-card-min:{chart_height}px"><div class="eyebrow">HISTORICAL RESULT</div><div class="metric-number">{fmt(best)}</div><div class="kpi-label">{"Lowest" if lower else "Highest"} displayed result</div><p>{escape(winners)}</p></div>',unsafe_allow_html=True)
        with st.expander('Exact evaluation results'):
            display=d[['label','review_count','raw_D_captured','capped_D_captured','capture_rate','hit_rate','no_decline_rate','realized_net_value']].copy()
            for col in ['capture_rate','hit_rate','no_decline_rate']: display[col]=display[col].map(lambda x:f'{x:.2%}')
            st.dataframe(display,hide_index=True,use_container_width=True)
        with st.expander('Optional allocation vs. full capacity vs. no review'):
            alloc=comparison(year,'Compare Policies',model=model,allocation=True)
            st.dataframe(alloc[['label','capacity','review_count','unused_capacity','capped_D_captured','realized_net_value']],hide_index=True,use_container_width=True)


def robustness_summary():
    r=robustness_results()
    st.subheader('Sensitivity Findings')
    a,b,c=st.columns(3,gap='medium')
    cards=[('Vulnerability effect',f'{r["main_delta"]:+.2f} / {r["clipped_delta"]:+.2f} pp','Capture-rate change · Main / Clipped RF · λ 0 → 2','sage'),('Economic assumptions',f'${r["utility_gain"]:,.0f}',f'Hypothetical utility gain · {r["fewer_reviews"]} fewer reviews · 20% capacity, $25/point, $150 cost','butter'),('Weight robustness',f'{r["weight_min"]:.2f}–{r["weight_max"]:.2f}%','Capture rate · Main RF · nine weight settings','sand')]
    for col,(title,value,label,tone) in zip([a,b,c],cards):
        col.markdown(f'<div class="robustness-tile {tone}"><h4>{escape(title)}</h4><strong>{escape(value)}</strong><p>{escape(label)}</p></div>',unsafe_allow_html=True)

def historical_sensitivity():
    st.markdown('**Historical evaluation · All test years**')
    d=table('sensitivity_summary')
    a,b,c=st.columns(3)
    analysis=a.selectbox('Sensitivity dimension',['capacity','lambda','economics','weights','cap','uncertainty'],key='hist_dimension')
    d=d[d.analysis==analysis]
    model=b.selectbox('Forecast model',d.model.unique().tolist(),key='hist_model')
    measure=c.selectbox('Historical measure',['Capped deterioration capture rate','Realized hypothetical net review utility','No-decline review rate','Raw deterioration captured','Capped deterioration captured'],key='hist_measure')
    d=d[d.model==model].copy(); d['no_decline_rate']=d.no_decline_reviews/d.review_count.replace(0,float('nan'))
    if analysis=='economics':
        rate=st.selectbox('Annual capacity',sorted(d.capacity_rate.unique()),format_func=lambda x:f'{x:.0%}',key='hist_capacity')
        d=d[(d.capacity_rate==rate)&(d.strategy=='Combined')].copy()
        v,unit,_=metric_values(d,measure); d['display_value']=v
        grid=d.pivot(index='value',columns='cost',values='display_value').sort_index()
        fig=heatmap(grid,'Review cost ($)','Value per point ($)',unit)
        if unit=='%': fig.update_traces(text=[[f'{x:.2f}%' for x in row] for row in grid.to_numpy()])
        st.plotly_chart(fig,use_container_width=True,config=CHART_CONFIG)
    else:
        x={'capacity':'capacity_rate','lambda':'lam','weights':'weights','cap':'cap','uncertainty':'method'}[analysis]
        d=d[d.strategy.isin(list(POLICIES)[:5])].copy()
        d['display_value']=metric_values(d,measure)[0]
        if analysis=='capacity': d[x]=d[x].map(lambda z:f'{z:.0%}')
        fig=go.Figure()
        for (name,g),color in zip(d.groupby('strategy',sort=False),['#668677','#d7b47d','#a0afa1','#d59472','#9b9890']):
            fig.add_bar(name=POLICIES[name],x=g[x].astype(str),y=g.display_value,marker_color=color)
        fig.update_layout(barmode='group'); fig.update_yaxes(title=measure)
        st.plotly_chart(style(fig,410),use_container_width=True,config=CHART_CONFIG)
    st.markdown('Comparisons across different caps or valuation assumptions require care.')
    if st.checkbox('Show official scenario results',key='show_sensitivity_table'):
        st.dataframe(d.drop(columns=['display_value'],errors='ignore'),hide_index=True,use_container_width=True)
