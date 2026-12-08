"""Read only the team's exported held-out evaluation tables; never feed outcomes to allocation."""
from .data_loader import read, MAIN, model_label
import numpy as np
POLICIES={'Combined':'Combined Score','Forecast-only':'Forecast Only','Vulnerability-only':'Vulnerability Only','Leverage-first':'Leverage First','Random':'Random Selection','Fill-capacity':'Full Capacity','No-review':'No Review'}
MEASURES={'Raw deterioration captured':('raw_D_captured','pp',False),'Capped deterioration captured':('capped_D_captured','pp',False),'Capped deterioration capture rate':('capture_rate','%',False),'No-decline review rate':('no_decline_rate','%',True),'Realized hypothetical net review utility':('realized_net_value','$',False)}

def table(name):
    return read('evaluation/official/'+name+'.csv')

def comparison(year,mode,model=None,strategy='Combined',allocation=False):
    d=table('all_models_summary' if year=='All test years' else 'all_models_yearly')
    if year!='All test years': d=d[d.target_year==int(year)]
    if mode=='Compare Policies' or allocation:
        d=d[d.model==model].copy()
        d=d[d.strategy.isin(['Combined','Fill-capacity','No-review'] if allocation else list(POLICIES)[:5])]
        d['label']=d.strategy.map(POLICIES)
    else:
        d=d[d.strategy==strategy].copy()
        d['label']=d.model.map(lambda x:model_label(tuple(x.split(' | '))))
    d['no_decline_rate']=d.no_decline_reviews/d.review_count.replace(0,np.nan)
    return d

def metric_values(d,measure):
    col,unit,lower=MEASURES[measure]
    return d[col]*(100 if unit=='%' else 1),unit,lower
