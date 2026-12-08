from dataclasses import dataclass
import numpy as np
import pandas as pd
from .data_loader import COMPONENTS,PRED

@dataclass(frozen=True)
class Scenario:
    capacity_pct: float=10
    cost: float=150
    value: float=50
    cap: float=10
    lam: float=1
    weights: tuple=(1,1,1,1)
    def __post_init__(self):
        if not np.isfinite([self.capacity_pct,self.cost,self.value,self.cap,self.lam,*self.weights]).all(): raise ValueError('Non-finite scenario')
        if not 0<=self.capacity_pct<=100 or self.cost<0 or self.value<=0 or self.cap<0 or self.lam<0: raise ValueError('Invalid scenario')
        normalize(self.weights)

def normalize(weights):
    w=np.asarray(weights,dtype=float)
    if w.shape!=(4,) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0: raise ValueError('At least one positive weight required')
    return w/w.sum()

def capacity(n,pct):
    # Annual capacity floor rule confirmed by Jiarui’s reference assumptions.
    return int(np.floor(n*pct/100+1e-10))

def expected_deterioration(pred,residuals,cap):
    pred=np.asarray(pred,dtype=float); residuals=np.asarray(residuals,dtype=float)
    if residuals.ndim!=1 or len(residuals)==0 or not np.isfinite(residuals).all(): raise ValueError('Invalid residual scenarios')
    return np.clip(-(pred[:,None]+residuals[None,:]),0,cap).mean(axis=1)

SELECTED='Selected for Review'; ELIGIBLE='Eligible but Not Selected'; INELIGIBLE='Not Eligible'

def allocate(frame,k,cost,value,lam):
    if k<0 or int(k)!=k or value<=0: raise ValueError('Invalid allocation')
    d=frame.copy()
    d['priority']=(1+lam*d['F'])*d['expected_deterioration']
    d['net_value']=value*d.priority-cost
    # Priority sorting equivalent to net value sorting for a positive common v.
    d=d.sort_values(['priority','company_id'],ascending=[False,True],kind='stable').reset_index(drop=True)
    d['rank']=np.arange(1,len(d)+1)
    d['eligible']=d.net_value>0
    d['selected']=d.eligible & (d['rank']<=k)
    d['status']=np.where(d.selected,SELECTED,np.where(d.eligible,ELIGIBLE,INELIGIBLE))
    return d

def calculate(frame,residuals,s):
    if frame.target_year.nunique()!=1: raise ValueError('Allocate separately within each year')
    d=frame.copy()
    d['F']=d[COMPONENTS].to_numpy() @ normalize(s.weights)
    d['expected_deterioration']=expected_deterioration(d[PRED],residuals,s.cap)
    return allocate(d,capacity(len(d),s.capacity_pct),s.cost,s.value,s.lam)

def summary(d,s):
    k=capacity(len(d),s.capacity_pct); n=int(d.selected.sum())
    return dict(portfolio=len(d),capacity=k,selected=n,eligible=int(d.eligible.sum()),unused=k-n,net=float(d.loc[d.selected,'net_value'].sum()),cost=n*s.cost)
