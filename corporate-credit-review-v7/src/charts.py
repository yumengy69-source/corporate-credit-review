import numpy as np
import plotly.graph_objects as go
from .decision_engine import SELECTED,ELIGIBLE,INELIGIBLE,capacity
from .data_loader import PRED
COLORS={SELECTED:'#668677',ELIGIBLE:'#D59472',INELIGIBLE:'#b9b6ad'}
INK='#343a35'; GRID='rgba(115,119,103,.13)'
CHART_CONFIG={'displayModeBar':False,'displaylogo':False,'scrollZoom':False,'doubleClick':False}
def style(fig,height=390):
    fig.update_layout(dragmode=False,height=height,margin=dict(l=15,r=20,t=30,b=15),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(family='Arial, sans-serif',color=INK,size=12),legend=dict(orientation='h',y=1.12,x=0),hoverlabel=dict(bgcolor='#fffaf0',font_color=INK),coloraxis_showscale=True)
    fig.update_xaxes(gridcolor=GRID,zerolinecolor=GRID,automargin=True,fixedrange=True)
    fig.update_yaxes(gridcolor=GRID,zerolinecolor=GRID,automargin=True,fixedrange=True)
    return fig

def decision_map(d,s,presentation=False):
    fig=go.Figure()
    for status in [INELIGIBLE,ELIGIBLE,SELECTED]:
        g=d[d.status==status]
        fig.add_trace(go.Scattergl(x=g.expected_deterioration,y=g.F,mode='markers',name=status,marker=dict(color=COLORS[status],size=8 if status==SELECTED else 6,opacity=.84 if status==SELECTED else .63),customdata=g[['company_id',PRED,'priority','net_value','rank']].to_numpy(),hovertemplate='<b>%{customdata[0]}</b><br>Forecast: %{customdata[1]:+.2f} pp<br>E[D]: %{x:.2f} pp<br>F: %{y:.3f}<br>Priority: %{customdata[2]:.2f}<br>Net value: $%{customdata[3]:,.2f}<br>Rank: %{customdata[4]}<extra>'+status+'</extra>'))
    f=np.linspace(0,1,101); k=capacity(len(d),s.capacity_pct)
    fig.add_trace(go.Scatter(x=s.cost/(s.value*(1+s.lam*f)),y=f,mode='lines',name='Eligibility boundary',line=dict(color='#a66c42',dash='dash',width=2),hoverinfo='skip'))
    if k>0 and int(d.eligible.sum())>k:
        cutoff=d.loc[d.selected,'priority'].min()
        fig.add_trace(go.Scatter(x=cutoff/(1+s.lam*f),y=f,mode='lines',name='Capacity cutoff',line=dict(color='#34483f',dash='dot',width=2),hoverinfo='skip'))
    fig.update_xaxes(title='Expected deterioration · pp',range=[-.1,max(s.cap,0.2)*1.06])
    fig.update_yaxes(title='Financial vulnerability · 0–1',range=[-.035,1.035])
    fig.update_layout(dragmode=False,clickmode='event+select')
    return style(fig,570 if presentation else 450)

def outlook(r):
    y=r.feature_year; current=100*r.profitability_t; prior=current-100*r.profitability_delta; future=current+r[PRED]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[y-1,y],y=[prior,current],mode='lines+markers+text',text=[f'{prior:.2f}%',f'{current:.2f}%'],textposition='top center',name='Observed financials',line=dict(color='#668677',width=3),marker=dict(size=9)))
    fig.add_trace(go.Scatter(x=[y,y+1],y=[current,future],mode='lines+markers+text',text=['',f'{future:.2f}%'],textposition='top center',name='Forecast',line=dict(color='#d88d68',width=3,dash='dash'),marker=dict(size=9)))
    # Reserve independent space for value labels and legend, including flat/negative series.
    lo,hi=min(prior,current,future),max(prior,current,future)
    span=max(hi-lo,abs(hi)*.05,abs(lo)*.05,1.0)
    fig=style(fig,340)
    fig.update_xaxes(tickvals=[y-1,y,y+1],range=[y-1.3,y+1.3],ticktext=[str(y-1),str(y),f'{y+1} forecast'])
    fig.update_yaxes(title='EBIT / assets (%)',range=[lo-.16*span,hi+.32*span])
    fig.update_traces(textfont=dict(size=12,color=INK),cliponaxis=False)
    fig.update_layout(margin=dict(l=26,r=28,t=18,b=84),legend=dict(orientation='h',x=.5,xanchor='center',y=-.24,yanchor='top',font=dict(size=11)))
    return fig

def heatmap(df,xlabel,ylabel,metric):
    fig=go.Figure(go.Heatmap(z=df.to_numpy(),x=[str(x) for x in df.columns],y=[str(y) for y in df.index],colorscale=[[0,'#f5ead4'],[.5,'#d8c29b'],[1,'#658575']],text=np.vectorize(lambda n:f'{n:,.0f}')(df.to_numpy()),texttemplate='%{text}',hovertemplate=xlabel+': %{x}<br>'+ylabel+': %{y}<br>'+metric+': %{z:,.2f}<extra></extra>',colorbar=dict(title=metric)))
    fig.update_xaxes(title=xlabel,type='category'); fig.update_yaxes(title=ylabel,type='category')
    return style(fig,320)
