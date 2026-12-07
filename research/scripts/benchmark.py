"""Run frozen B02 paired Branin experiment; write every ledger, no replacements."""
from pathlib import Path
import json, csv, hashlib, sys, platform
import numpy as np
from bayes_strategy.domain import BRANIN
from bayes_strategy.search import search, SearchFailure
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'protocols/B02_predeclared.json'
OUT=ROOT/'evidence/B02'
OPT=0.39788735772973816

def branin(p):
    x,y=p
    return (y-5.1*x*x/(4*np.pi**2)+5*x/np.pi-6)**2+10*(1-1/(8*np.pi))*np.cos(x)+10

def main():
    cfg=json.loads(PROTOCOL.read_text()); OUT.mkdir(parents=True,exist_ok=True)
    results=[]; rows=[]
    for seed in cfg['search_seeds']:
        initial=None
        for method in cfg['methods']:
            try:
                led=search(lambda p:-branin(p),BRANIN,method,seed,budget=cfg['total_unique_per_method_per_seed'],n_initial=cfg['initial_unique'],pool_size=cfg['pool_size'])
                error=None
            except SearchFailure as exc:
                led=exc.ledger; error=str(exc)
            summary=led.summary(); best=-np.inf
            for row in led.rows:
                if row['status']=='ok': best=max(best,row['value'])
                rows.append(dict(seed=seed,method=method,evaluation=row['evaluation'],stage=row['stage'],x=row['params'][0],y=row['params'][1],objective=row['value'],regret=-OPT-best if np.isfinite(best) else None,status=row['status'],ei=row.get('ei'),seconds=row['seconds']))
            record=dict(seed=seed,method=method,error=error,**summary,warning_count=len(led.warnings),final_regret=-OPT-best if np.isfinite(best) else None)
            (OUT/f'ledger_{seed}_{method}.json').write_text(json.dumps(dict(summary=record,rows=led.rows,warnings=led.warnings,models=led.models),indent=2,allow_nan=False))
            results.append(record)
            prefix=[(r['params'],r['value']) for r in led.rows[:cfg['initial_unique']]]
            if initial is None: initial=prefix
            elif initial!=prefix: raise AssertionError('Initial observations differ')
            print(seed,method,record['final_regret'],round(summary['elapsed_seconds'],3),error,flush=True)
            for name,data in [('runs.csv',results),('evaluations.csv',rows)]:
                with (OUT/name).open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
    (OUT/'run_metadata.json').write_text(json.dumps(dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),python=sys.version,platform=platform.platform(),numpy=np.__version__,optimum=OPT,sign='maximize negative Branin',completed_runs=len(results)),indent=2))
if __name__=='__main__': main()
