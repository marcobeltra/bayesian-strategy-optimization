"""Post-hoc descriptive diagnostics; run from any directory with --root B03S.
No optimization, no new scenarios. Fixed 50% daily target, same next-open cost accounting.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def passive(m, start, stop, exposure, bps=5):
    n=len(m.assets); target=np.full(n, exposure/n); old=np.zeros(n); rows=[]
    for i in range(start,stop):
        ov=m.open[i]/m.close[i-1]; of=1+old@(ov-1); pre=old*ov/of
        cost=0.; rate=bps/10000
        for _ in range(30):
            v=rate*np.abs(target*(1-cost)-pre).sum()
            if abs(v-cost)<1e-14: cost=v; break
            cost=v
        else: raise ArithmeticError('cost convergence')
        intra=m.close[i]/m.open[i]; df=1+target@(intra-1)
        rows.append((of*(1-cost)*df-1,cost)); old=target*intra/df
    return np.array(rows)

def stats(r):
    wealth=np.r_[1,np.cumprod(1+r)]; vol=np.std(r)*np.sqrt(252)
    return dict(net_return=wealth[-1]-1,vol=vol,sharpe=252*np.mean(r)/vol if vol>1e-12 else 0.,max_drawdown=np.min(wealth/np.maximum.accumulate(wealth)-1))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).parent);a=p.parse_args();sys.path.insert(0,str(a.root/'src'))
    from bayes_strategy.synthetic import generate_stationary
    from bayes_strategy.strategy import Market
    a.out.mkdir(parents=True,exist_ok=True); rows=[]; daily=[]; parity=[]
    for exp,lo,hi in [('B03R',1000,1500),('B03S',1900,2400)]:
        d=pd.read_csv(a.root/'evidence'/exp/'daily.csv.gz')
        if exp=='B03R':d=d[d.window=='holdout'].assign(arm='standard',group=lambda x:x.seed)
        for seed,v in d.groupby('seed'):
            market=Market(generate_stationary(int(seed),hi)); eq=v[v.method=='equal_weight'].sort_values('date'); r=eq.net.to_numpy(); full=passive(market,lo,hi,1); half=passive(market,lo,hi,.5)
            error=np.max(np.abs(full[:,0]-r));parity.append(error);assert error<1e-12
            assert np.max(np.abs(full[:,1]-eq.cost.to_numpy()))<1e-12
            assert np.all(passive(market,lo,hi,0)==0)
            group=int(v.group.iloc[0]); arm='standard' if exp=='B03R' else 'benchmark'
            rows.append(dict(experiment=exp,seed=seed,group=group,arm=arm,method='equal_weight_50',exposure=.5,beta=np.cov(half[:,0],r,ddof=0)[0,1]/np.var(r),alpha_ann=252*(np.mean(half[:,0])-np.cov(half[:,0],r,ddof=0)[0,1]/np.var(r)*np.mean(r)),**stats(half[:,0])))
            daily.extend(dict(experiment=exp,seed=seed,group=group,date=date,net=val,cost=cost) for date,(val,cost) in zip(eq.date,half))
            for (arm,method),w in v.groupby(['arm','method']):
                w=w.sort_values('date'); assert np.array_equal(w.date,eq.date); y=w.net.to_numpy(); b=np.cov(y,r,ddof=0)[0,1]/np.var(r); alpha=252*(y.mean()-b*r.mean())
                rows.append(dict(experiment=exp,seed=seed,group=group,arm=arm,method=method,exposure=w[['Asset A','Asset B','Asset C','Asset D']].to_numpy().mean(),beta=b,alpha_ann=alpha,**stats(y)))
    z=pd.DataFrame(rows);z.to_csv(a.out/'path_metrics.csv',index=False);pd.DataFrame(daily).to_csv(a.out/'passive_50_daily.csv.gz',index=False,compression={'method':'gzip','mtime':0}); cols=['exposure','beta','alpha_ann','net_return','vol','sharpe','max_drawdown'];g=z.groupby(['experiment','group','arm','method'])[cols].mean().reset_index();g.to_csv(a.out/'group_metrics.csv',index=False);s=g.groupby(['experiment','arm','method'])[cols].median();s.to_csv(a.out/'summary.csv');print('PASS: 40 identical-path passive 100% comparisons; max daily error',max(parity));print(s.to_string())
    pairs=[]
    for (exp,arm),v in g[g.method=='bo'].groupby(['experiment','arm']):
        for comp in ['random','sobol','fixed','equal_weight','equal_weight_50']:
            w=g[(g.experiment==exp)&(g.method==comp)&(g.arm==(arm if exp=='B03R' or comp in ['random','sobol'] else 'benchmark'))]; x=v.set_index('group');y=w.set_index('group');assert x.index.equals(y.index)
            for metric in ['net_return','sharpe']:
                delta=x[metric]-y[metric];pairs.append(dict(experiment=exp,arm=arm,comparator=comp,metric=metric,median=delta.median(),wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),n=len(delta)))
    pd.DataFrame(pairs).to_csv(a.out/'paired_summary.csv',index=False);print(pd.DataFrame(pairs).to_string(index=False))
    for exp in ['B02','B03R','B03S']:
        r=pd.read_csv(a.root/'evidence'/exp/'runs.csv');print(exp,'median timings',r.groupby((['arm'] if exp=='B03S' else [])+['method'])[['elapsed_seconds','objective_seconds','model_seconds','acquisition_seconds']].median().to_string())
if __name__=='__main__':main()
