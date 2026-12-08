"""Presentation-only figures derived from the locked evaluation tables."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .charts import style
from .data_loader import MAIN, GROUP
from .ui_helpers import BASELINE, CLIPPED
from .historical import comparison, table

MODELS = [(BASELINE, 'Zero Change', '#b9b6ad'), (MAIN, 'Main RF', '#d59472'), (CLIPPED, 'Clipped RF', '#668677')]

def paired_results(metrics):
    g = metrics[(metrics.target_year.astype(str)=='all') & (metrics.subset=='all firms')]
    hist = comparison('All test years', 'Compare Models', strategy='Combined')
    rows=[]
    for key,label,color in MODELS:
        m=g.loc[(g[GROUP]==list(key)).all(axis=1)]
        h=hist.loc[hist.model==' | '.join(key)]
        if len(m)!=1 or len(h)!=1: raise ValueError('Missing paired research result')
        rows.append(dict(label=label,color=color,mae=float(m.mae_pp.iloc[0]),capture=100*float(h.capture_rate.iloc[0]),reviews=int(h.review_count.iloc[0])))
    if len({r['reviews'] for r in rows})!=1: raise ValueError('Review counts do not match')
    return rows

def paired_chart(metrics):
    rows=paired_results(metrics)
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.12,subplot_titles=('Prediction MAE ↓','Deterioration capture rate ↑'))
    for col,key,suffix in [(1,'mae',' pp'),(2,'capture','%')]:
        vals=[r[key] for r in rows]
        fig.add_trace(go.Bar(x=vals,y=[r['label'] for r in rows],orientation='h',marker_color=[r['color'] for r in rows],text=[f'{v:.2f}{suffix}' for v in vals],textposition='outside',cliponaxis=False,hovertemplate='%{y}: %{text}<extra></extra>',showlegend=False),row=1,col=col)
        fig.update_xaxes(range=[0,max(vals)*1.35],row=1,col=col,showgrid=True,nticks=4,ticksuffix='%' if key=='capture' else '')
    fig=style(fig,270)
    fig.update_yaxes(autorange='reversed',showgrid=False)
    fig.update_layout(margin=dict(l=15,r=28,t=52,b=25),bargap=.42,showlegend=False,uniformtext_minsize=12,uniformtext_mode='show')
    fig.update_annotations(font_size=14)
    return fig

def robustness_results():
    d=table('sensitivity_summary')
    lam=d[(d.analysis=='lambda')&(d.strategy=='Combined')]
    def delta(model):
        g=lam[lam.model==model].set_index('lam')
        return 100*(g.loc[2,'capture_rate']-g.loc[0,'capture_rate'])
    w=d[(d.analysis=='weights')&(d.strategy=='Combined')&(d.model=='forest_with_changes')]
    econ=d[(d.analysis=='economics')&(d.model=='forest_with_changes')&(d.capacity_rate==.2)&(d.value==25)&(d.cost==150)].set_index('strategy')
    return {'main_delta':delta('forest_with_changes'),'clipped_delta':delta('forest_with_changes_clipped'), 'weight_min':100*w.capture_rate.min(),'weight_max':100*w.capture_rate.max(),'utility_gain':econ.loc['Combined','realized_net_value']-econ.loc['Fill-capacity','realized_net_value'],'fewer_reviews':int(econ.loc['Fill-capacity','review_count']-econ.loc['Combined','review_count'])}
