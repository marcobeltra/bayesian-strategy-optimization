"""Independent ledger and daily-return audit; group-level descriptive comparisons."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from bayes_strategy.domain import STRATEGY
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/'evidence/B03S'; P=ROOT/'protocols/B03S_predeclared.json'; C=json.loads(P.read_text()); S=json.loads((O/'selection_frozen.json').read_text()); E=pd.read_csv(O/'evaluations.csv'); M=pd.read_csv(O/'metrics.csv'); D=pd.read_csv(O/'daily.csv.gz'); R=pd.read_csv(O/'runs.csv'); arms=list(C['arms']); methods=C['methods']; keys=['group','seed','path','arm','method'];
assert hashlib.sha256(P.read_bytes()).hexdigest()==S['protocol_sha256']; assert hashlib.sha256((O/'selection_frozen.json').read_bytes()).hexdigest()==(O/'selection_frozen.sha256').read_text().split()[0]
assert len(E)==4320 and E.training_paths.sum()==10080 and len(M)==360 and len(D)==180000 and len(R)==90 and len(S['selected'])==90
assert not M.duplicated(keys).any(); assert (R.attempted==48).all() and (R.unique==48).all() and (R.successful==48).all() and (R.failed==0).all()
for (g,a),v in E.groupby(['group','arm']):
    prefix=None
    for method,w in v.groupby('method'):
        w=w.sort_values('evaluation'); assert list(w.evaluation)==list(range(1,49)) and not w.duplicated(['fast','slow','rsi']).any(); assert np.isfinite(w.objective).all() and np.allclose(w.objective.cummax(),w.best_so_far)
        for p in w[['fast','slow','rsi']].itertuples(index=False,name=None):assert STRATEGY.canonical(p)==p
        pref=w.iloc[:16][['fast','slow','rsi','objective']].to_numpy();assert prefix is None or np.array_equal(pref,prefix);prefix=pref
        s=next(x for x in S['selected'] if x['group']==g and x['arm']==a and x['method']==method); b=w.loc[w.objective.idxmax()];assert tuple(s['params'])==tuple(b[['fast','slow','rsi']]) and s['selected_evaluation']==b.evaluation and np.isclose(s['train_objective'],b.objective,atol=1e-12);assert s['training_seeds']==C['scenarios'][str(g)][:C['arms'][a]['paths']] and s['max_parity_error']<1e-10
        l=json.loads((O/f'ledger_{g}_{a}_{method}.json').read_text());assert len(l['rows'])==48 and all(x['status']=='ok' for x in l['rows']); assert np.allclose([x['value'] for x in l['rows']],w.objective,atol=1e-12)
lookup=M.set_index(keys)
for key,v in D.groupby(keys):
    row=lookup.loc[key]; n=v.net.to_numpy(); g=v.gross.to_numpy(); wealth=np.r_[1,np.cumprod(1+n)]; sd=n.std(ddof=0); sh=0 if sd<=1e-12 else np.sqrt(252)*n.mean()/sd
    assert len(v)==500 and v.date.is_monotonic_increasing and v.date.is_unique; assert np.isclose(row.sharpe,sh,atol=1e-11) and np.isclose(row.net_return,wealth[-1]-1) and np.isclose(row.gross_return,np.prod(1+g)-1) and np.isclose(row.max_drawdown,(wealth/np.maximum.accumulate(wealth)-1).min())
    assert np.isclose(row.turnover,v.turnover.sum()) and np.allclose(v.cost,.0005*v.turnover,atol=1e-13) and np.isclose(row.exposure,v[['Asset A','Asset B','Asset C','Asset D']].to_numpy().mean()) and row.entries==v.entries.sum() and row.exits==v.exits.sum() and (n>-1).all() and v[['Asset A','Asset B','Asset C','Asset D']].isin([0,1]).all().all()
for g,v in M.groupby('group'):
    assert set(v.seed)==set(C['scenarios'][str(g)]) and len(v)==36; assert (v.groupby(['arm','method']).size()==3).all()
cols=['sharpe','net_return','gross_return','max_drawdown','turnover','exposure','entries','exits','cost_fraction_sum']; G=M.groupby(['group','arm','method'])[cols].mean().reset_index();G.to_csv(O/'group_metrics.csv',index=False)
A=G.groupby(['arm','method'])[cols].agg(['median','mean',lambda x:x.quantile(.25),lambda x:x.quantile(.75)]);A.columns=[f'{a}_{b if b in ["median","mean"] else "q25" if b=="<lambda_0>" else "q75"}' for a,b in A.columns]; A.to_csv(O/'summary.csv'); V=G.pivot(index='group',columns=['arm','method'],values='sharpe'); pairs=[]
for a in arms:
    for c in ['random','sobol','fixed','equal_weight','cash']:
        for group,delta in (V[a,'bo']-V[(a if c in methods else 'benchmark'),c]).items():pairs.append(dict(group=group,comparison='optimizer',arm=a,method='bo',comparator=c,delta=delta))
for method in methods:
    for a,b in [('multi900','single900'),('multi1800','multi900'),('multi1800','single900')]:
        for group,delta in (V[a,method]-V[b,method]).items():pairs.append(dict(group=group,comparison='training_design',arm=a,method=method,comparator=b,delta=delta))
Q=pd.DataFrame(pairs);Q.to_csv(O/'paired.csv',index=False); Q.groupby(['comparison','arm','method','comparator']).delta.agg(median='median',mean='mean',wins=lambda x:(x>1e-12).sum(),ties=lambda x:(abs(x)<=1e-12).sum(),losses=lambda x:(x<-1e-12).sum()).to_csv(O/'paired_summary.csv')
print('PASS: hashes, 90 ledgers, 4320 unique-per-run objective evaluations, 10080 underlying training backtests, common prefixes, frozen selections, 360 holdout portfolios, 180000 daily rows, recomputed metrics, costs, exposure, positions; 10 independent groups used for paired summaries.');print(A[['sharpe_median','net_return_median','max_drawdown_median','exposure_median']].to_string());print(pd.read_csv(O/'paired_summary.csv').to_string(index=False)); print('Warning count',R.warning_count.sum(),'fallbacks',R.fallback.sum(),'max reference parity error',R.max_parity_error.max())
