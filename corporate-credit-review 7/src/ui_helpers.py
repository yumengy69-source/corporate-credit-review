"""Pure presentation helpers. No forecasting or allocation is performed here."""
from .data_loader import MAIN, model_label
from .decision_engine import SELECTED, ELIGIBLE, INELIGIBLE, capacity

BASELINE=('Zero change','none','original')
CLIPPED=('Random forest','current_levels_and_changes','clipped')
STATUS_CLASS={SELECTED:'selected',ELIGIBLE:'eligible',INELIGIBLE:'ineligible'}

def model_option(key):
    tag='Main model' if key==MAIN else 'Baseline' if key==BASELINE else 'Robustness check'
    return f'{tag} · {model_label(key)}' if key!=BASELINE else 'Baseline · Zero change'

def compact_model_option(key):
    """Short, unique labels; underlying model keys and results are untouched."""
    if key==MAIN: return 'Main · Random forest'
    if key==BASELINE: return 'Baseline · Zero change'
    if key==CLIPPED: return 'Robustness · Clipped forest'
    model,features,target=key
    short={'Linear regression':'OLS','Regression tree':'Tree','Random forest':'Forest'}.get(model,model)
    return f'{short} · {"Levels" if features=="current_levels" else "Changes"} · {target.title()}'

def portfolio_insight(t):
    unreviewed=t['eligible']-t['selected']
    if t['capacity']==0:
        lead='No review slots are available.'
    elif t['unused']:
        lead=f'{t["unused"]:,} slots remain unused because additional reviews have non-positive expected net value.'
    else:
        lead='Review capacity is fully utilized.'
    return f'{lead} {unreviewed:,} eligible firms remain unreviewed.' if unreviewed else lead

def explore_cases(d,s):
    k=capacity(len(d),s.capacity_pct)
    selected=d.loc[d.selected]; eligible=d.loc[d.status==ELIGIBLE]; rejected=d.loc[d.status==INELIGIBLE]
    return {'Highest priority':d.iloc[0].company_id if len(d) else None,
            'Near capacity cutoff':selected.iloc[-1].company_id if k>0 and len(eligible) and len(selected) else None,
            'Eligible but not selected':eligible.iloc[0].company_id if len(eligible) else None,
            'Not eligible':rejected.iloc[0].company_id if len(rejected) else None}

def decision_reason(r,k,s):
    if r.status==SELECTED: return f'Positive expected net value; rank #{r["rank"]:,} is within the {k:,} available review slots.'
    if r.status==ELIGIBLE: return f'Positive expected net value, but rank #{r["rank"]:,} exceeds the {k:,} available review slots.'
    return f'Expected net value is non-positive at the current break-even priority of {s.cost/s.value:.3f}.'

def forecast_slice(metrics,year,subset,features,treatment,show_all):
    g=metrics[(metrics.target_year.astype(str)==year)&(metrics.subset==subset)].copy()
    if features!='Both': g=g[(g.feature_set==features)|(g.feature_set=='none')]
    if treatment!='Both': g=g[(g.training_target==treatment)|(g.model=='Zero change')]
    if not show_all:
        g=g[(g.model=='Zero change')|((g.model=='Random forest')&(g.feature_set==('current_levels' if features=='current_levels' else 'current_levels_and_changes')))]
    return g
