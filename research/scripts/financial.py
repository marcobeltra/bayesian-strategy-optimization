"""Frozen B03 experiment. Run train and freeze all choices before evaluating holdouts."""
from pathlib import Path
import hashlib, json, os, platform, sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd
from bayes_strategy.synthetic import generate_stationary
from bayes_strategy.strategy import Market
from bayes_strategy.domain import STRATEGY
from bayes_strategy.search import search, SearchFailure
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'evidence/B03R'; PROTOCOL=ROOT/'protocols/B03R_predeclared.json'
C=json.loads(PROTOCOL.read_text()); METHODS=C['methods']; ALL=METHODS+C['benchmarks']

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def path_jobs(): return [(scenario,seed) for scenario,seeds in C['scenarios'].items() for seed in seeds]
def data(scenario,seed): return generate_stationary(seed,C['n_days'])
def train(job):
    scenario,seed=job; frames=data(scenario,seed); lo,hi=C['train']; market=Market({k:v.iloc[:hi].copy() for k,v in frames.items()}); rows=[]; selections=[]; prefix=None
    for method in METHODS:
        try: led=search(lambda p:market.run(p,lo,hi,C['cost_bps']).objective,STRATEGY,method,seed+10000,C['budget'],C['initial_unique'],C['pool_size'])
        except SearchFailure as exc:
            dump(OUT/f'ledger_{seed}_{method}_FAILED.json',dict(rows=exc.ledger.rows,summary=exc.ledger.summary(),warnings=exc.ledger.warnings,models=exc.ledger.models)); raise
        summary=led.summary(); common=[(r['params'],r['value']) for r in led.rows[:C['initial_unique']]]
        if prefix is None: prefix=common
        else: assert prefix==common
        assert summary['attempted']==summary['unique']==summary['successful']==C['budget'] and summary['failed']==0
        dump(OUT/f'ledger_{seed}_{method}.json',dict(rows=led.rows,summary=summary,warnings=led.warnings,models=led.models))
        best=led.best; selections.append(dict(scenario=scenario,seed=seed,method=method,params=list(best['params']),selected_evaluation=best['evaluation'],train_objective=best['value'],warning_count=len(led.warnings),**summary))
        best_so_far=-np.inf
        for r in led.rows:
            best_so_far=max(best_so_far,r['value']); rows.append(dict(scenario=scenario,seed=seed,method=method,evaluation=r['evaluation'],fast=r['params'][0],slow=r['params'][1],rsi=r['params'][2],objective=r['value'],best_so_far=best_so_far,seconds=r['seconds']))
    print('TRAIN',scenario,seed,[(s['method'],round(s['train_objective'],5)) for s in selections],flush=True)
    return selections,rows

def evaluate(job):
    scenario,seed,selected=job; frames=data(scenario,seed); market=Market(frames); metrics=[]; daily=[]; sensitivity=[]
    for method in ALL:
        p=tuple(selected[method]['params']) if method in METHODS else tuple(C['fixed_trend']) if method=='fixed' else None
        kind='strategy' if p is not None else method
        for window in ('train','holdout'):
            lo,hi=C[window]; result=market.run(p,lo,hi,C['cost_bps'],kind); m=result.metrics()
            if window=='train' and method in METHODS: assert abs(m['sharpe']-selected[method]['train_objective'])<1e-12
            metrics.append(dict(scenario=scenario,seed=seed,method=method,window=window,fast=p[0] if p else None,slow=p[1] if p else None,rsi=p[2] if p else None,**m))
            d=result.daily.copy(); d.insert(0,'date',d.index.strftime('%Y-%m-%d')); d.insert(0,'window',window); d.insert(0,'method',method); d.insert(0,'seed',seed); d.insert(0,'scenario',scenario)
            for a in market.assets: d[a]=result.positions[a].astype(int).to_numpy()
            daily.append(d.reset_index(drop=True))
            if window=='holdout':
                for cost in (0,10): sensitivity.append(dict(scenario=scenario,seed=seed,method=method,cost_bps=cost,**market.run(p,lo,hi,cost,kind).metrics()))
    print('HOLDOUT',scenario,seed,[(x['method'],round(x['sharpe'],5)) for x in metrics if x['window']=='holdout'],flush=True)
    return metrics,daily,sensitivity

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'selection_frozen.json').exists(): raise RuntimeError('Refusing to overwrite frozen experiment; use a new output directory for reproduction')
    t=perf_counter(); h=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(); assert (OUT/'protocol_frozen.sha256').read_text().split()[0]==h
    workers=int(os.getenv('B03_WORKERS','2'))
    with ProcessPoolExecutor(max_workers=workers) as pool: tr=list(pool.map(train,path_jobs()))
    selections=[s for a,b in tr for s in a]; rows=[r for a,b in tr for r in b]
    assert len(selections)==30 and len(rows)==1440
    dump(OUT/'selection_frozen.json',dict(protocol_sha256=h,selected=selections)); selhash=hashlib.sha256((OUT/'selection_frozen.json').read_bytes()).hexdigest(); (OUT/'selection_frozen.sha256').write_text(selhash+'  selection_frozen.json\n')
    pd.DataFrame(rows).to_csv(OUT/'evaluations.csv',index=False); pd.DataFrame(selections).drop(columns='params').to_csv(OUT/'runs.csv',index=False)
    print('ALL PARAMETERS FROZEN',selhash,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool: results=list(pool.map(evaluate,[(scenario,seed,{s['method']:s for s in selections if s['seed']==seed}) for scenario,seed in path_jobs()]))
    metrics=pd.DataFrame([m for a,b,c in results for m in a]); daily=pd.concat([d for a,b,c in results for d in b],ignore_index=True); sens=pd.DataFrame([s for a,b,c in results for s in c]); metrics.to_csv(OUT/'metrics.csv',index=False); daily.to_csv(OUT/'daily.csv.gz',index=False,compression={'method':'gzip','mtime':0}); sens.to_csv(OUT/'cost_sensitivity.csv',index=False)
    dump(OUT/'run_metadata.json',dict(protocol_sha256=h,selection_sha256=selhash,python=sys.version,platform=platform.platform(),workers=workers,elapsed_seconds=perf_counter()-t,paths=len(path_jobs()),search_runs=len(selections),search_evaluations=len(rows),metric_rows=len(metrics),daily_rows=len(daily)))
if __name__=='__main__': main()
