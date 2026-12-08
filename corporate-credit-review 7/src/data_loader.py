from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['company_id','feature_year','target_year']
GROUP = ['model','feature_set','training_target']
PRED = 'predicted_profitability_change_pp'
ACTUAL = 'profitability_change_pp'
COMPONENTS = ['vulnerability_leverage','vulnerability_liquidity','vulnerability_profitability','vulnerability_retained_earnings']
MAIN = ('Random forest','current_levels_and_changes','original')
FEATURE_LABELS = {'none':'No features','current_levels':'Current only','current_levels_and_changes':'Current + changes'}
def model_label(key):
    m,f,t=key
    return f'{m} · {FEATURE_LABELS[f]} · {t.title()}' if f!='none' else 'Zero change · Baseline'

def read(path):
    return pd.read_csv(ROOT/'data'/path, float_precision='round_trip')

def verify_keys(frame, n=None):
    if (n is not None and len(frame)!=n) or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any() or frame.company_id.duplicated().any():
        raise ValueError('Invalid or duplicate company keys')
    if not (frame.target_year == frame.feature_year+1).all():
        raise ValueError('Invalid fiscal-year chronology')
    if not np.isfinite(frame.select_dtypes('number').to_numpy()).all():
        raise ValueError('Non-finite numeric data')

def key_index(frame):
    return pd.MultiIndex.from_frame(frame[KEYS]).sort_values()

@lru_cache(maxsize=1)
def load():
    contexts={s:read(f'decision/financial_context_{s}.csv') for s in ('train','validation','test')}
    for s,n in [('train',3142),('validation',233),('test',2815)]:
        d=contexts[s]; verify_keys(d,n)
        if ACTUAL in d or PRED in d or not d[COMPONENTS].apply(lambda x:x.between(0,1).all()).all(): raise ValueError('Invalid context')
        if not np.allclose(d[COMPONENTS].mean(axis=1),d.F_equal_weight,atol=1e-12): raise ValueError('F mismatch')
    sets=[set(d.company_id) for d in contexts.values()]
    if len(set.union(*sets))!=6190: raise ValueError('Split overlap')
    pred=read('predictions/predictions.csv'); res=read('predictions/validation_residuals.csv')
    locks=read('predictions/model_selection.csv'); metrics=read('predictions/test_errors.csv')
    outcomes=read('evaluation/y_test.csv'); verify_keys(outcomes,2815)
    context=contexts['test']; assert key_index(context).equals(key_index(outcomes))
    models={}; residuals={}
    for key,g in pred.groupby(GROUP,sort=False):
        verify_keys(g,2815)
        if ACTUAL in g or not key_index(g).equals(key_index(context)): raise ValueError('Prediction mismatch')
        models[key]=context.merge(g[KEYS+[PRED]],on=KEYS,validate='one_to_one')
    for key,g in res.groupby(GROUP,sort=False):
        verify_keys(g,233)
        if not key_index(g).equals(key_index(contexts['validation'])) or not np.allclose(g[ACTUAL]-g[PRED],g.residual_pp): raise ValueError('Residual mismatch')
        residuals[key]=g.residual_pp.to_numpy()
    assert len(models)==13 and models.keys()==residuals.keys()
    assert list(locks.loc[locks.main_for_policy,GROUP].itertuples(index=False,name=None))==[MAIN]
    assert context.groupby('target_year').size().to_dict()=={2016:193,2017:286,2018:2336}
    return models,residuals,locks,metrics,outcomes
