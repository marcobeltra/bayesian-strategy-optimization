"""Frozen multi-path experiment; persist all training selections before holdout."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import os, hashlib, json, platform, sys
import numpy as np
import pandas as pd
from bayes_strategy.synthetic import generate_stationary
from bayes_strategy.strategy import Market
from bayes_strategy.robust import path_objective,fast_sharpe
from bayes_strategy.domain import STRATEGY
from bayes_strategy.search import search,SearchFailure
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'protocols/B03S_predeclared.json'; C=json.loads(P.read_text()); OUT=Path(os.environ.get('B03S_OUTPUT',ROOT/'evidence/B03S')); METHODS=C['methods']; ARMS=C['arms']
def dump(p,o): p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def hash_(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def train(job):
    g,seeds=job; mk=[Market(generate_stationary(s,C['holdout'][0])) for s in seeds]; selected=[]; rows=[]
    for arm,a in ARMS.items():
        lo,hi=a['train']; subset=mk[:a['paths']]; prefix=None
        for method in METHODS:
            try: led=search(lambda p:path_objective(subset,p,lo,hi,C['cost_bps']),STRATEGY,method,55000+int(g),C['budget'],C['initial_unique'],C['pool_size'])
            except SearchFailure as exc:
                dump(OUT/f'ledger_{g}_{arm}_{method}_FAILED.json',dict(rows=exc.ledger.rows,summary=exc.ledger.summary(),warnings=exc.ledger.warnings,models=exc.ledger.models));raise
            summary=led.summary(); common=[(r['params'],r['value']) for r in led.rows[:C['initial_unique']]]
            if prefix is None: prefix=common
            else: assert prefix==common
            assert summary['attempted']==summary['unique']==summary['successful']==48 and summary['failed']==0
            dump(OUT/f'ledger_{g}_{arm}_{method}.json',dict(rows=led.rows,summary=summary,warnings=led.warnings,models=led.models))
            best=led.best; p=best['params']; reference=[m.run(p,lo,hi,C['cost_bps']).objective for m in subset]; fast=[fast_sharpe(m,p,lo,hi,C['cost_bps']) for m in subset]; err=max(abs(x-y) for x,y in zip(reference,fast)); assert err<1e-10 and abs(np.mean(reference)-best['value'])<1e-10
            selected.append(dict(group=int(g),arm=arm,method=method,params=list(p),train_objective=best['value'],training_seeds=seeds[:a['paths']],training_reference=reference,max_parity_error=err,selected_evaluation=best['evaluation'],warning_count=len(led.warnings),**summary))
            running=-np.inf
            for r in led.rows:
                running=max(running,r['value']); rows.append(dict(group=int(g),arm=arm,method=method,evaluation=r['evaluation'],fast=r['params'][0],slow=r['params'][1],rsi=r['params'][2],objective=r['value'],best_so_far=running,seconds=r['seconds'],training_paths=a['paths']))
    print('TRAIN',g,[(r['arm'],r['method'],round(r['train_objective'],4)) for r in selected],flush=True);return selected,rows

def evaluate(job):
    g,seeds,selected=job; metrics=[]; daily=[]; lo,hi=C['holdout']
    for k,s in enumerate(seeds):
        mk=Market(generate_stationary(s,C['n_days'])); short=Market(generate_stationary(s,lo)); assert np.array_equal(mk.open[:lo],short.open) and np.array_equal(mk.close[:lo],short.close)
        for item in selected+[dict(arm='benchmark',method=m,params=C['fixed_trend'] if m=='fixed' else None) for m in C['benchmarks']]:
            p=tuple(item['params']) if item['params'] is not None else None; kind='strategy' if p is not None else item['method']; result=mk.run(p,lo,hi,C['cost_bps'],kind)
            ids=dict(group=int(g),seed=s,path=k+1,arm=item['arm'],method=item['method']); metrics.append(dict(**ids,**result.metrics()))
            d=result.daily.copy();d.insert(0,'date',d.index.strftime('%Y-%m-%d'))
            for name,val in ids.items():d[name]=val
            for a in mk.assets:d[a]=result.positions[a].astype(int).to_numpy()
            daily.append(d.reset_index(drop=True))
    print('HOLDOUT',g,flush=True);return metrics,daily

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'selection_frozen.json').exists():raise RuntimeError('Refusing to overwrite experiment')
    h=hash_(P);assert (OUT/'protocol_frozen.sha256').read_text().split()[0]==h
    t=perf_counter();workers=int(os.environ.get('B03S_WORKERS','4')); jobs=list(C['scenarios'].items())
    with ProcessPoolExecutor(max_workers=workers) as pool: tr=list(pool.map(train,jobs))
    selected=[s for a,b in tr for s in a];rows=[r for a,b in tr for r in b]; assert len(selected)==90 and len(rows)==4320 and sum(r['training_paths'] for r in rows)==10080
    pd.DataFrame(rows).to_csv(OUT/'evaluations.csv',index=False); dump(OUT/'selection_frozen.json',dict(protocol_sha256=h,selected=selected));sh=hash_(OUT/'selection_frozen.json');(OUT/'selection_frozen.sha256').write_text(sh+'  selection_frozen.json\n');print('ALL SELECTIONS FROZEN',sh,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool: result=list(pool.map(evaluate,[(g,seeds,[r for r in selected if r['group']==int(g)]) for g,seeds in jobs]))
    m=pd.DataFrame([x for a,b in result for x in a]); d=pd.concat([x for a,b in result for x in b],ignore_index=True); m.to_csv(OUT/'metrics.csv',index=False);d.to_csv(OUT/'daily.csv.gz',index=False,compression={'method':'gzip','mtime':0}); pd.DataFrame(selected).to_csv(OUT/'runs.csv',index=False)
    dump(OUT/'run_metadata.json',dict(protocol_sha256=h,selection_sha256=sh,python=sys.version,platform=platform.platform(),workers=workers,elapsed_seconds=perf_counter()-t,search_runs=len(selected),objective_evaluations=len(rows),underlying_training_backtests=sum(r['training_paths'] for r in rows),holdout_backtests=len(m),daily_rows=len(d),reference_training_replays=sum(len(r['training_seeds']) for r in selected),max_parity_error=max(r['max_parity_error'] for r in selected)))
if __name__=='__main__':main()
