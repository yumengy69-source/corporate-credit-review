"""Adapter for Daniel's unmodified formal policy implementation."""
import numpy as np
from . import official_policy
from .data_loader import COMPONENTS
from .decision_engine import normalize, capacity, SELECTED, ELIGIBLE, INELIGIBLE
POLICY_STATUS='Daniel official policy'

def run_policy(frame,residuals,scenario):
    if frame.target_year.nunique()!=1:
        raise ValueError('Allocate separately within each year')
    d=frame.copy()
    # Daniel accepts F_equal_weight; pass the current weighted F on a copy.
    d['F']=np.clip(d[COMPONENTS].to_numpy() @ normalize(scenario.weights),0,1)
    lookup=d.set_index('company_id')['F_equal_weight']
    d['F_equal_weight']=d['F']
    d=official_policy.run_policy(d,residuals,capacity=capacity(len(d),scenario.capacity_pct),value_per_point=scenario.value,review_cost=scenario.cost,vulnerability_weight=scenario.lam,deterioration_cap=scenario.cap)
    d['F_equal_weight']=d.company_id.map(lookup)
    d=d.rename(columns={'expected_deterioration_pp':'expected_deterioration','priority_score':'priority'})
    d['status']=np.where(d.selected,SELECTED,np.where(d.eligible,ELIGIBLE,INELIGIBLE))
    return d
