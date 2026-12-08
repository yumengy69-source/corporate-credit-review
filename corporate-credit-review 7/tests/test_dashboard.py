from dataclasses import replace
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from src.data_loader import load,MAIN,KEYS,COMPONENTS,GROUP,PRED,ACTUAL,read
from src.decision_engine import Scenario,allocate,summary,capacity,normalize,expected_deterioration,SELECTED,ELIGIBLE,INELIGIBLE
from src.policy_adapter import run_policy
from src.charts import decision_map,outlook,heatmap
from src.evaluation import sensitivity

@pytest.fixture(scope='module')
def data(): return load()

@pytest.fixture(scope='module')
def baseline(data):
    m,r,*_=data; f=m[MAIN].query('target_year==2018'); s=Scenario(); return f,r[MAIN],s,run_policy(f,r[MAIN],s)

def test_data_counts_and_model_keys(data):
    m,r,locks,metrics,o=data
    assert len(m)==len(r)==13
    assert all(len(d)==2815 and ACTUAL not in d for d in m.values())
    assert all(len(d)==233 for d in r.values())
    assert len(o)==2815 and len(metrics)==104
    assert set(m[MAIN].target_year)=={2016,2017,2018}

def test_training_percentiles():
    train=read('decision/financial_context_train.csv')
    for split in ['train','validation','test']:
        df=read(f'decision/financial_context_{split}.csv')
        for raw,comp,reverse in zip(['leverage_t','current_ratio_t','profitability_t','retained_earnings_ratio_t'],COMPONENTS,[False,True,True,True]):
            ref=np.sort(train[raw].to_numpy()); x=df[raw].to_numpy(); p=(np.searchsorted(ref,x,'left')+np.searchsorted(ref,x,'right'))/(2*len(ref))
            if reverse: p=1-p
            np.testing.assert_allclose(p,df[comp],atol=1e-12)

def test_all_delivered_forecast_metrics(data):
    models,_,_,metrics,o=data
    for key,d in models.items():
        z=d.merge(o,on=KEYS,validate='one_to_one'); z['error']=(z[ACTUAL]-z[PRED]).abs()
        for row in metrics[(metrics[GROUP]==list(key)).all(axis=1)].itertuples(index=False):
            a=z if str(row.target_year)=='all' else z[z.target_year==int(row.target_year)]
            if row.subset=='large declines': a=a[a[ACTUAL]<=-10]
            assert len(a)==row.n
            assert a.error.mean()==pytest.approx(row.mae_pp)
            assert a.error.median()==pytest.approx(row.median_ae_pp)

def test_ta_example_and_exhaustive_optimum():
    f=pd.DataFrame({'company_id':['A','B','C'],'expected_deterioration':[3,4,2],'F':[.9,.1,0]})
    s=Scenario(capacity_pct=100); d=allocate(f,3,s.cost,s.value,s.lam)
    assert d.company_id.tolist()==['A','B','C']
    assert d.priority.tolist()==pytest.approx([5.7,4.4,2])
    assert d.net_value.tolist()==pytest.approx([135,70,-50])
    assert d.loc[d.selected,'company_id'].tolist()==['A','B']
    assert summary(d,s)['unused']==1 and summary(d,s)['net']==pytest.approx(205)
    for k in range(4):
        best=max(sum(d.net_value.iloc[i] for i in ix) for j in range(k+1) for ix in combinations(range(3),j))
        assert allocate(f,k,150,50,1).query('selected').net_value.sum()==pytest.approx(best)

def test_deterioration_scenario_scalar():
    p=[-2,3,0]; r=[-3,0,4]
    a=expected_deterioration(p,r,4)
    assert a==pytest.approx([sum(min(4,max(0,-(x+y))) for y in r)/3 for x in p])
    assert (expected_deterioration(p,r,0)==0).all()

def test_boundaries_and_ties():
    f=pd.DataFrame({'company_id':['B','A','C'],'expected_deterioration':[4,4,3],'F':[0,0,0]})
    assert allocate(f,1,150,50,0).status.tolist()==[SELECTED,ELIGIBLE,INELIGIBLE]
    assert allocate(f,1,150,50,0).iloc[0].company_id=='A'
    assert not allocate(f,0,150,50,0).selected.any()
    assert not allocate(f,3,300,50,0).selected.any()
    assert allocate(f,10,150,50,0).selected.sum()==2
    assert capacity(193,10)==19 and capacity(0,10)==0
    with pytest.raises(ValueError): normalize([0,0,0,0])
    assert normalize([2,1,1,0]).tolist()==[.5,.25,.25,0]

def test_baseline_real_data(baseline):
    f,r,s,d=baseline; t=summary(d,s)
    assert (t['portfolio'],t['capacity'],t['selected'],t['eligible'],t['unused'])==(2336,233,233,2272,0)
    assert t['net']==pytest.approx(137474.403101852)
    assert d.iloc[0].company_id=='C4157'
    assert ACTUAL not in d
    np.testing.assert_allclose(d.F,d[COMPONENTS].mean(axis=1))
    assert (d.expected_deterioration.between(0,s.cap)).all()
    assert (d.loc[d.selected,'net_value']>0).all()

def test_cost_value_rank_invariance_and_demo(baseline):
    f,r,s,d=baseline
    for q in [replace(s,cost=600),replace(s,value=25),replace(s,cost=0,value=100),replace(s,capacity_pct=0)]:
        a=run_policy(f,r,q)
        # Official policy sorts net value, not priority. Floating-point ties may reorder.
        np.testing.assert_allclose(a.priority.to_numpy(),d.priority.to_numpy(),rtol=1e-12,atol=1e-12)
        assert set(a.company_id)==set(d.company_id)
        assert a.selected.sum()<=capacity(len(a),q.capacity_pct)
    q=replace(s,cost=600); t=summary(run_policy(f,r,q),q)
    assert (t['selected'],t['unused'])==(208,25)

def test_weight_lambda_cap_model_effects(baseline,data):
    f,r,s,d=baseline
    for q in [replace(s,lam=0),replace(s,weights=(1,0,0,0)),replace(s,cap=5)]:
        a=run_policy(f,r,q); assert not a.company_id.equals(d.company_id)
    a=run_policy(f,r,replace(s,lam=0)); np.testing.assert_allclose(a.priority,a.expected_deterioration)
    a=run_policy(f,r,replace(s,weights=(1,0,0,0))); np.testing.assert_allclose(a.F,a[COMPONENTS[0]])
    m,res,*_=data; k=('Zero change','none','original'); a=run_policy(m[k].query('target_year==2018'),res[k],s); assert a.expected_deterioration.nunique()==1

def test_every_model_year_and_zero_selection(data):
    m,r,*_=data
    for key,frame in m.items():
        for year,f in frame.groupby('target_year'):
            for s in [Scenario(),Scenario(capacity_pct=0),Scenario(cap=0)]:
                d=run_policy(f,r[key],s); t=summary(d,s)
                assert len(d)==len(f) and t['selected']<=t['capacity'] and t['unused']>=0
                assert (d.selected==(d.eligible & (d['rank']<=t['capacity']))).all()
                if s.capacity_pct==0 or s.cap==0: assert t['selected']==0

def test_plotly_figures_and_sensitivity(baseline):
    f,r,s,d=baseline
    fig=decision_map(d,s); assert len(fig.data)==5
    assert sum(len(g.x) for g in fig.data[:3])==len(d)
    fig.to_json(); outlook(d.iloc[0]).to_json()
    q=replace(s,capacity_pct=100); a=run_policy(f,r,q); assert len(decision_map(a,q).data)==4
    q=replace(s,capacity_pct=0); a=run_policy(f,r,q); assert len(decision_map(a,q).data)==4
    t=sensitivity(f,r,s,'cost',[150,600],'value',[50],'selected')
    assert t.iloc[0].tolist()==[233,208]
    heatmap(t,'Cost','Value','Selected').to_json()

def test_v2_fixed_chart_axes_and_config(baseline):
    from src.charts import CHART_CONFIG, style
    import plotly.graph_objects as go
    f,r,s,d=baseline
    figs=[decision_map(d,s),outlook(d.iloc[0]),style(go.Figure(go.Bar(x=[1],y=[1]))),heatmap(sensitivity(f,r,s,'cost',[150,600],'value',[50],'selected'),'Cost','Value','Selected')]
    assert CHART_CONFIG=={'displayModeBar':False,'displaylogo':False,'scrollZoom':False,'doubleClick':False}
    for fig in figs:
        assert fig.layout.dragmode is False
        assert fig.layout.xaxis.fixedrange is True
        assert fig.layout.yaxis.fixedrange is True
        fig.to_json()
    assert figs[0].layout.clickmode=='event+select'

def test_v3_dynamic_insight_and_explorer(baseline):
    from src.ui_helpers import portfolio_insight,explore_cases,decision_reason
    f,r,s,d=baseline; t=summary(d,s)
    assert 'fully utilized' in portfolio_insight(t) and '2,039 eligible' in portfolio_insight(t)
    cases=explore_cases(d,s)
    assert cases['Highest priority']=='C4157'
    assert d.loc[d.company_id==cases['Near capacity cutoff'],'rank'].item()==233
    assert d.loc[d.company_id==cases['Eligible but not selected'],'status'].item()==ELIGIBLE
    assert d.loc[d.company_id==cases['Not eligible'],'status'].item()==INELIGIBLE
    for q in [s,replace(s,cost=600),replace(s,capacity_pct=0),replace(s,cap=0),replace(s,capacity_pct=100)]:
        result=run_policy(f,r,q); k=capacity(len(result),q.capacity_pct); t=summary(result,q); cases=explore_cases(result,q)
        assert all(x is None or x in set(result.company_id) for x in cases.values())
        if t['selected']==0: assert cases['Near capacity cutoff'] is None
        if t['eligible']==t['selected']: assert cases['Eligible but not selected'] is None
        if t['eligible']==t['portfolio']: assert cases['Not eligible'] is None
        for row in [result.iloc[0],result.iloc[-1]]:
            text=decision_reason(row,k,q)
            assert ('non-positive' in text)==(row.status==INELIGIBLE)
    q=replace(s,cost=600); result=run_policy(f,r,q)
    assert '25 slots remain unused' in portfolio_insight(summary(result,q))

def test_v3_prediction_filters_and_main_model_tags(data):
    from src.ui_helpers import forecast_slice,model_option,BASELINE,CLIPPED
    m,r,locks,metrics,o=data
    g=forecast_slice(metrics,'all','all firms','Both','Both',False)
    assert set(g[GROUP].itertuples(index=False,name=None))=={MAIN,BASELINE,CLIPPED}
    assert len(forecast_slice(metrics,'all','all firms','Both','Both',True))==13
    for year in ['all','2016','2017','2018']:
        for subset in ['all firms','large declines']:
            for features in ['Both','current_levels','current_levels_and_changes']:
                for treatment in ['Both','original','clipped']:
                    for show_all in [True,False]:
                        g=forecast_slice(metrics,year,subset,features,treatment,show_all)
                        assert not g.empty and g[GROUP].duplicated().sum()==0
                        assert (g.target_year.astype(str)==year).all() and (g.subset==subset).all()
                        if not show_all: assert len(g)<=3
    assert model_option(MAIN).startswith('Main model')
    assert model_option(BASELINE).startswith('Baseline')
    assert model_option(CLIPPED).startswith('Robustness check')

def test_v3_chart_labels_and_presentation(baseline):
    f,r,s,d=baseline; row=d.iloc[0]
    fig=outlook(row)
    assert fig.data[0].y[0]==pytest.approx(100*(row.profitability_t-row.profitability_delta))
    assert fig.data[1].y[-1]==pytest.approx(100*row.profitability_t+row[PRED])
    assert fig.data[1].line.dash=='dash' and fig.data[1].text[-1].endswith('%')
    a,b=decision_map(d,s),decision_map(d,s,presentation=True)
    assert b.layout.height>a.layout.height and len(a.data)==len(b.data)
    for x,y in zip(a.data,b.data):
        np.testing.assert_array_equal(x.x,y.x); np.testing.assert_array_equal(x.y,y.y)

def test_v4_compact_model_labels(data):
    from src.ui_helpers import compact_model_option,BASELINE,CLIPPED
    models,*_=data
    labels=[compact_model_option(k) for k in models]
    assert len(labels)==len(set(labels))==13
    assert compact_model_option(MAIN)=='Main · Random forest'
    assert compact_model_option(BASELINE).startswith('Baseline')
    assert compact_model_option(CLIPPED).startswith('Robustness')
    assert max(map(len,labels))<=32


def test_v4_outlook_label_space_and_unchanged_values(baseline):
    _,_,_,d=baseline
    for i in [0,1,10,len(d)//2,len(d)-1,d.profitability_t.idxmin(),d.profitability_t.idxmax(),d[PRED].idxmin(),d[PRED].idxmax()]:
        r=d.loc[i]; fig=outlook(r)
        y=[100*(r.profitability_t-r.profitability_delta),100*r.profitability_t,100*r.profitability_t+r[PRED]]
        np.testing.assert_allclose(fig.data[0].y,y[:2]); np.testing.assert_allclose(fig.data[1].y,y[1:])
        low,high=fig.layout.yaxis.range
        assert low<min(y)<=max(y)<high
        assert fig.layout.xaxis.range[0]<r.feature_year-1<r.feature_year+1<fig.layout.xaxis.range[1]
        assert fig.layout.legend.y<0 and fig.layout.margin.b>=80
        assert all(t.cliponaxis is False for t in fig.data)
        assert fig.layout.xaxis.fixedrange and fig.layout.yaxis.fixedrange


def test_official_reference(baseline):
    f,r,s,d=baseline
    reference=read('evaluation/official/reference_scenario.csv')
    chosen=d[d.selected]
    assert chosen.company_id.tolist()==reference.company_id.tolist()
    np.testing.assert_allclose(chosen.net_value,reference.net_value,rtol=1e-10)
    ref=read('evaluation/official/reference_summary.csv').query("strategy=='Combined'").iloc[0]
    actual=read('evaluation/y_test.csv')
    z=chosen.merge(actual[KEYS+[ACTUAL]],on=KEYS,validate='one_to_one')
    cap=np.clip(-z[ACTUAL],0,s.cap)
    assert cap.sum()==pytest.approx(ref.capped_D_captured)
    assert (s.value*(1+s.lam*z.F)*cap-s.cost).sum()==pytest.approx(ref.realized_net_value)
    assert chosen.net_value.sum()==pytest.approx(ref.expected_combined_net_value)


def test_official_evaluation_tables():
    from src.historical import table,comparison,metric_values,MEASURES
    d=table('all_models_yearly'); assert len(d)==273 and d.model.nunique()==13
    assert len(table('sensitivity_summary'))==714
    for year in ['All test years',2016,2017,2018]:
        for model in d.model.unique():
            p=comparison(year,'Compare Policies',model=model)
            assert len(p)==5 and p.review_count.nunique()==1
            for measure in MEASURES:
                assert np.isfinite(metric_values(p,measure)[0]).all()
        p=comparison(year,'Compare Models'); assert len(p)==13 and p.review_count.nunique()==1
    main=comparison('All test years','Compare Policies',model=' | '.join(MAIN))
    assert main.loc[main.strategy=='Combined','capture_rate'].item()==pytest.approx(.200301,abs=1e-6)


def test_v7_paired_evidence(data):
    from src.research_visuals import paired_results,paired_chart
    metrics=data[3]; rows=paired_results(metrics)
    assert [r['reviews'] for r in rows]==[280,280,280]
    np.testing.assert_allclose([r['mae'] for r in rows],[41.72130172500105,71.49978225981498,42.92318416101149])
    np.testing.assert_allclose([r['capture'] for r in rows],[14.450780634421157,20.030102549674076,20.876772164642414])
    fig=paired_chart(metrics)
    assert len(fig.data)==2 and tuple(fig.data[0].y)==tuple(fig.data[1].y)
    assert fig.layout.xaxis.fixedrange and fig.layout.xaxis2.fixedrange
    assert fig.layout.dragmode is False
    np.testing.assert_allclose(fig.data[0].x,[r['mae'] for r in rows])
    np.testing.assert_allclose(fig.data[1].x,[r['capture'] for r in rows])


def test_v7_robustness_findings():
    from src.research_visuals import robustness_results
    r=robustness_results()
    assert r['main_delta']>0 and r['clipped_delta']<0
    assert r['weight_max']-r['weight_min']<.25
    assert r['fewer_reviews']==124
    assert r['utility_gain']==pytest.approx(983.6297316958171)
