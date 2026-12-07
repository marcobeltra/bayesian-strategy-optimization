"""Descriptive generator diagnostics; no parameter selection or outcome filtering."""
from pathlib import Path
import json
import pandas as pd
from bayes_strategy.synthetic import generate_stationary, REGIME_NAMES,REGIME_SHIFT
ROOT=Path(__file__).resolve().parents[1]
c=json.loads((ROOT/'protocols/B03R_predeclared.json').read_text()); d=[]
for seed in c['scenarios']['stationary_regime']:
    f=generate_stationary(seed,c['n_days'])['Asset A']
    for w in ('train','holdout'):
        a,b=c[w]; p=f.Regime.iloc[a:b].value_counts(normalize=True).reindex(REGIME_NAMES,fill_value=0)
        d.append({'seed':seed,'window':w,**p.to_dict(),'annual_diffusion_drift':.09+p.to_numpy()@REGIME_SHIFT})
pd.DataFrame(d).to_csv(ROOT/'evidence/B03R/regime_diagnostics.csv',index=False)
