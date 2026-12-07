"""Rebuild paired IS/OOS Sharpe table from frozen records."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]
rows=[]
for study,unit in [('B03R','seed'),('B03S','group')]:
 d=pd.read_csv(r/f'research/evidence/{study}/runs.csv');d['arm']=d.arm if 'arm' in d else 'standard'
 for arm,g in d.groupby('arm'):
  x=g.pivot(index=unit,columns='method',values='train_objective')
  for c in ['random','sobol']:
   v=x.bo-x[c];rows.append((study,arm,'IS',c,len(v),v.median(),(v>1e-12).sum(),(v.abs()<=1e-12).sum(),(v< -1e-12).sum()))
g=pd.read_csv(r/'diagnostics/group_metrics.csv')
for study,d in g.groupby('experiment'):
 for arm in [x for x in d.arm.unique() if x!='benchmark']:
  x=d[d.arm.isin([arm,'benchmark'])].pivot(index='group',columns='method',values='sharpe')
  for c in ['random','sobol','fixed','equal_weight','equal_weight_50','cash']:
   v=x.bo-x[c]; rows.append((study,arm,'OOS',c,len(v),v.median(),(v>1e-12).sum(),(v.abs()<=1e-12).sum(),(v< -1e-12).sum()))
t=pd.DataFrame(rows,columns=['study','arm','window','comparator','n','median_delta','wins','ties','losses']); assert (t.n==10).all();t.to_csv(r/'docs/paired_results.csv',index=False)
