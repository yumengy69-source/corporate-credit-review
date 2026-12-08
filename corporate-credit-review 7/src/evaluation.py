"""Forward-looking scenario calculations using Daniel’s official policy; separate from historical evaluation."""
from dataclasses import replace
import pandas as pd
from .decision_engine import summary
from .policy_adapter import run_policy

def sensitivity(frame,residuals,s,field_x,xs,field_y,ys,metric):
    rows=[]
    for y in ys:
        row=[]
        for x in xs:
            scenario=replace(s,**{field_x:x,field_y:y})
            row.append(summary(run_policy(frame,residuals,scenario),scenario)[metric])
        rows.append(row)
    return pd.DataFrame(rows,index=ys,columns=xs)
