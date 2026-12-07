"""Validate and summarize frozen financial experiment without changing its design."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from bayes_strategy.domain import STRATEGY
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'evidence/B03R'
cfg=json.loads((ROOT/'protocols/B03R_predeclared.json').read_text()); frozen=json.loads((OUT/'selection_frozen.json').read_text()); m=pd.read_csv(OUT/'metrics.csv'); e=pd.read_csv(OUT/'evaluations.csv'); d=pd.read_csv(OUT/'daily.csv.gz'); s=pd.read_csv(OUT/'cost_sensitivity.csv'); r=pd.read_csv(OUT/'runs.csv')
assert hashlib.sha256((ROOT/'protocols/B03R_predeclared.json').read_bytes()).hexdigest()==frozen['protocol_sha256']; assert hashlib.sha256((OUT/'selection_frozen.json').read_bytes()).hexdigest()==(OUT/'selection_frozen.sha256').read_text().split()[0]
assert len(e)==1440 and len(m)==120 and len(d)==84000 and len(s)==120 and len(r)==30
for seed,g in e.groupby('seed'):
    common=None
    for method,v in g.groupby('method'):
        v=v.sort_values('evaluation'); assert list(v.evaluation)==list(range(1,49)); assert not v.duplicated(['fast','slow','rsi']).any(); assert np.isfinite(v.objective).all(); assert np.allclose(v.objective.cummax(),v.best_so_far)
        for p in v[['fast','slow','rsi']].itertuples(index=False,name=None): assert STRATEGY.canonical(p)==p
        pref=v.iloc[:16][['fast','slow','rsi','objective']].to_numpy(); assert common is None or np.array_equal(pref,common); common=pref
        best=v.loc[v.objective.idxmax()]; sel=next(x for x in frozen['selected'] if x['seed']==seed and x['method']==method); assert tuple(sel['params'])==tuple(best[['fast','slow','rsi']]); assert sel['selected_evaluation']==best.evaluation
        mm=m[(m.seed==seed)&(m.method==method)]; assert np.allclose(mm[['fast','slow','rsi']],np.array(sel['params'])); assert np.isclose(mm[mm.window=='train'].sharpe.iloc[0],best.objective,atol=1e-12)
for key,v in d.groupby(['scenario','seed','method','window']):
    row=m[(m.scenario==key[0])&(m.seed==key[1])&(m.method==key[2])&(m.window==key[3])].iloc[0]; n=v.net.to_numpy(); g=v.gross.to_numpy(); wealth=np.r_[1,np.cumprod(1+n)]; sd=n.std(ddof=0); sh=0 if sd<=1e-12 else np.sqrt(252)*n.mean()/sd
    assert v.date.is_monotonic_increasing and v.date.is_unique and len(v)==(900 if key[3]=='train' else 500); assert np.isclose(row.sharpe,sh,atol=1e-11); assert np.isclose(row.net_return,wealth[-1]-1); assert np.isclose(row.gross_return,np.prod(1+g)-1); assert np.isclose(row.max_drawdown,(wealth/np.maximum.accumulate(wealth)-1).min()); assert np.isclose(row.turnover,v.turnover.sum()); assert np.allclose(v.cost,.0005*v.turnover,atol=1e-13); assert np.isclose(row.exposure,v[['Asset A','Asset B','Asset C','Asset D']].to_numpy().mean()); assert row.entries==v.entries.sum() and row.exits==v.exits.sum(); assert (n>-1).all(); assert (v[['Asset A','Asset B','Asset C','Asset D']].isin([0,1])).all().all()
assert (r.attempted==48).all() and (r.unique==48).all() and (r.failed==0).all()
cols=['sharpe','gross_return','net_return','max_drawdown','turnover','entries','exits','cost_fraction_sum','exposure']
agg=m.groupby(['scenario','window','method'])[cols].agg(['median',lambda x:x.quantile(.25),lambda x:x.quantile(.75)]); agg.columns=[f'{a}_{b if b=="median" else "q25" if b=="<lambda_0>" else "q75"}' for a,b in agg.columns]; agg.to_csv(OUT/'summary.csv')
p=m.pivot(index=['scenario','seed','method'],columns='window',values='sharpe').reset_index(); p['oos_minus_is']=p.holdout-p.train; p.to_csv(OUT/'generalization.csv',index=False)
pair=[]
for (scenario,seed),v in p.groupby(['scenario','seed']):
    v=v.set_index('method');
    for comp in ['random','sobol','fixed','equal_weight','cash']:
        pair.append(dict(scenario=scenario,seed=seed,comparator=comp,train_delta=v.loc['bo','train']-v.loc[comp,'train'],holdout_delta=v.loc['bo','holdout']-v.loc[comp,'holdout']))
pd.DataFrame(pair).to_csv(OUT/'paired.csv',index=False)
ss=pd.concat([s,m[m.window=='holdout'].assign(cost_bps=5)],ignore_index=True); ss.groupby(['scenario','method','cost_bps'])[['sharpe','net_return']].median().to_csv(OUT/'cost_summary.csv')
print('PASS: protocol and selection hashes, 30 equal budgets, canonical/unique coordinates, shared initial designs, training selection, frozen holdout parameters, daily dates, independent metric recomputation, costs, positions, all 120 portfolio rows and 84,000 daily rows')
print(agg.loc['stationary_regime'][['sharpe_median','net_return_median','max_drawdown_median','turnover_median']].to_string()); print(pd.DataFrame(pair).query("scenario=='stationary_regime'").groupby('comparator')[['train_delta','holdout_delta']].agg(['median',lambda x:(x>0).sum()]).to_string()); print(r.groupby('method')[['elapsed_seconds','warning_count','fallback']].agg(['median','sum']).to_string())
